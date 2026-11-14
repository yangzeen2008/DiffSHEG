# -*- coding: utf-8 -*-
"""Publish completed E487 CPU prep and E488 actual sixth-column measurements."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e488_same_point_direction13_20261020'
PREP='logs/e487_existing_direction13_preparation_20261020'


def main():
    read=lambda n:json.loads((ROOT/NS/n).read_bytes())
    outcome=read('actual_outcome_v1.json');admission=read('independent_actual_current_point_response_readback_v1.json')
    result=read('six_current_columns_comparison_result_v1.json');extension=read('all22_five_column_certificates_direction13_extension_v1.json')
    audit=read('independent_six_column_extensions_readback_v1.json');gpu=read('GPU_worker_result_v1.json');cpu=read('CPU_review_v1.json')
    assert not outcome['errors'] and admission['current_direction_admitted'] and not admission['actual_point_passed']
    assert audit['status']=='PASS_ALL22_INDEPENDENT_PROJECTIONS_ELIMINATION_RANK_AND_NATIVE_EXITS'
    replay=json.loads((ROOT/PREP/'CPU_real_analytic_replay_v1.json').read_bytes())
    prepo=json.loads((ROOT/PREP/'CPU_owned_outcome_v1.json').read_bytes())
    inventory=json.loads((ROOT/read('run_consumed_v1.json')['resource_inventory_binding']['path']).read_bytes())
    seconds=outcome['owner_seconds'];projection=result['current13_weighted_slack_slope'];surviving=result['prior22_certificates_still_prove_six_column_infeasibility']
    rank6=result['selected_six_rows_rank6']
    details=json.loads((ROOT/cpu['details_binding']['path']).read_bytes())
    face=next(r for r in details['native_rows'] if r['metric']=='face_range_absolute_error/other_face/min')
    raw=next(r for r in details['primitive_rows'] if r['key']=='raw_face/27/11')
    arm=next(r for r in details['native_rows'] if r['metric']=='amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/right_arm')
    local_pair=('两项原生误差沿已有第13方向的负朝向，其一阶响应都为负，提供了同时降低两项误差的局部信息。' if arm['plus_derivative']>0 and face['plus_derivative']>0 else
                '两项原生误差的符号响应需要保留在后续联合保护分析中。')
    meaning=(f'此前22组证据中仍有{surviving}组能精确消去全部六列，旧证据已足以继续排除六列仿射模型。' if surviving else
        '此前22组证据均不能再精确消去新增的第13方向响应；它们不能直接证明六列模型无解。这不等于已经证明六列模型可行。')
    report=f'''# E488：第13方向真实同点JVP及当前六列响应完成

第13方向真实采集和完整 CPU 复核已完成，总耗时 **{seconds:.3f}秒**。原 GPU/CPU 进程、Job 和物理句柄均已关闭。现在真正来自同一 E470 点的方向为 **[6,21,9,20,1,13]**，其余17列仍是旧锚点数据。

## 本次实测

- CPU准备先用原第13方向的真实历史 JVP 回放173项指标和5985项物理量，耗时{replay['seconds']:.3f}秒，资源已闭。
- 第13方向是此前已保存的右臂内部姿态参数梯度；原始归一化符号+1，与沿已有方向的正朝向+1分别核对。完整原始、命名及归一化摘要通过；没有重新生成梯度或改变原23个参数系数。
- GPU启动前资源快照：`{inventory['nvidia_stdout'].strip()}`；可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，原资源门槛达标。
- 13个原始数组与 E470 逐字节一致，9个切向量、3处历史递推和唯一60帧拼接通过；每网络800次场求值。
- 当前173指标/5985物理量导数、11970原始保护侧、13680 OR备选完成 Torch/SciPy 复核与独立读回；参数 VJP 伴随一致性仍未测。

## 对上轮六项冲突补充了什么信息

上轮选定嘴部能量下限、整体面部能量下限、右臂能量上限、右指整段姿态上限、左指内部姿态上限和眼部原坐标下限六侧。保持原证明乘子不变，第13方向在当前点的加权余量导数为 **{projection:.15g}**，原五列仍精确为0。

旧锚点用于选择该方向的对应投影为 `{extension['selected_old_anchor_direction13_weighted_slack_slope']:.15g}`；本次结论来自实际当前响应，未把旧值填入当前矩阵。

选定六行在六列仿射模型中的秩6检查为 **{rank6}**，精确720项行列式展开与独立消元结果一致。{meaning}

对全部22组旧证书都保存了精确的新列加权响应、原五列零残差和当前基准余量。此前五列模型的精确不可行结论保持成立，其适用范围不自动扩展到新增六列。

## 与右臂、眼部卡点的具体关系

第13方向源于右臂内部姿态梯度，通过共享网络也影响 `eyeLookDownRight` 的当前唯一最小值坐标 `raw_face/27/11`。本次测得该原始坐标沿已有方向正朝向的导数为 `{raw['plus_derivative']:.15g}`，对应原指标 `face_range_absolute_error/other_face/min` 的导数为 `{face['plus_derivative']:.15g}`；右臂30–40帧原生幅度误差指标的导数为 `{arm['plus_derivative']:.15g}`。

两者对应同一当前活动坐标；数值描述的是方向响应，尚未选择实际修正朝向或步长。原始坐标值仍为 `{raw['value']:.17g}`，原指标值仍为 `{face['current_E470_value']:.17g}`，其原上限 `{face['original_cap']:.17g}` 未改变，当前仍失败。

右臂原指标当前值仍为 `{arm['current_E470_value']:.17g}`、原上限 `{arm['original_cap']:.17g}`，当前仍失败。独立复核检查了全部六方向的右臂能量到原生幅度误差链式导数，以及眼部原坐标到原生最小值指标的符号关系。

{local_pair}这不代表所有原保护同时满足，也不是有限参数步的质量改善；未据此选择修正系数或生成参数点。

## 完整边界与下一步

真实质量仍为 **163/173、38/42区域、1439/1440下限、7/7 OR**，原11失败侧、原有增益及退化记录完整保留。新增的是方向信息，尚无质量改善结论。

本次没有选修正系数、步长或 OR 见证，没有生成新参数点、求解、训练或自动重试；默认推理及检查点不变，未读 sealed holdout。六行秩或旧证书的新列响应都不能代表有限参数步安全。

下一阶段仅在 CPU 上检查真实六列模型与全部原界的联合可行性，再判断是否有依据构造候选点。本次未自动启动该阶段，也未启动其他 GPU 批次。

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒、GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒、CPU复核{cpu['CPU_seconds']:.3f}秒；CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB。

证据：[实际结果](actual_outcome_v1.json)、[独立当前响应读回](independent_actual_current_point_response_readback_v1.json)、[当前六列矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_v1.json)、[全部173项当前响应](all173_current_columns06_21_09_20_01_13_v1.json)、[全部11失败侧](all11_failed_sides_current_columns06_21_09_20_01_13_v1.json)、[全部22旧证书的新列响应](all22_five_column_certificates_direction13_extension_v1.json)、[独立证书及进程复核](independent_six_column_extensions_readback_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep_report=f'''# E487：已有第13方向CPU准备完成

已保存第13方向的同点JVP适配器、执行器及CPU复核模块，原归一化+1和已有方向朝向+1分别绑定。源码六处旧数据索引表达式独立读回均为第13列。

真实历史JVP解析回放173/5985通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及物理句柄关闭。准备阶段没有模型调用或CUDA初始化，没有把历史切向量移接到当前点。

资源达标后，独立单次E488实际任务已完成。见[第13方向真实测量与当前六列](../e488_same_point_direction13_20261020/result_summary_zh.md)。

证据：[真实CPU回放](CPU_real_analytic_replay_v1.json)、[符号及实际索引读回](independent_direction13_preflight_readback_v1.json)、[CPU清理](CPU_owned_outcome_v1.json)、[固定实际执行范围](next_one_same_point_JVP_execution_scope_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep_report)
    notice=(f'> **2026-10-20 E488第13方向真实同点JVP与当前六列完成**：总{seconds:.3f}秒，13原始数组逐字节不变，当前173/5985与全部原保护核验、原生资源闭。'
        f'当前列[6,21,9,20,1,13]，原选定六侧的新列加权响应{projection:.9g}、六行秩6={rank6}；旧22证书仍消去六列的数量{surviving}。'
        '尚未据此判断全部六列原界联合可行性，真实163/173不变，无新点/求解/训练。下一仅CPU分析六列。见[真实第13方向及证书响应]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E488第13方向真实同点JVP与当前六列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-488 |' not in raw
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-488 | 同一E470点/已有第13方向真实JVP与当前六列 | 原raw+1/方向+1，13原始/9切向量及全部当前原界 | 实测{seconds:.3f}秒、资源闭；六行秩6={rank6}，22组旧证书仍有效数量{surviving} | [第13方向及六列响应](../'+NS+'/result_summary_zh.md) | 163/173不变；旧证书失效不等于全部原界可行或有限步安全 | 已完成，无新点/求解/训练；下一CPU联合分析六列 |',
        f'| E-487 | 第13方向同点JVP的符号、索引与CPU准备 | 原始归一化+1/沿既有方向+1，原历史JVP解析回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒，原进程/Job/句柄闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | CPU准备不是当前响应，实测另记E488 | 已完成，E488单次真实验证已完成 |']
    raw=raw.replace(b'| E-486 |',(nl.join(rows)+nl).encode('utf8')+b'| E-486 |',1);path.write_bytes(raw)
    print('Published completed E487/E488 real current sixth column')


if __name__=='__main__':main()
