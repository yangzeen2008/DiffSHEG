# -*- coding: utf-8 -*-
"""Publish completed E496 preparation and E497 real ninth-column evidence."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e497_same_point_direction04_20261020'
PREP='logs/e496_existing_direction04_preparation_20261020'


def main():
    read=lambda path:json.loads((ROOT/path).read_bytes())
    result=read(NS+'/nine_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_nine_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json')
    cpu=read(NS+'/CPU_review_v1.json');replay=read(PREP+'/CPU_real_analytic_replay_v1.json')
    token=read(NS+'/run_consumed_v1.json');inventory=read(token['resource_inventory_binding']['path'])
    details=read(cpu['details_binding']['path'])
    assert not actual['errors'] and inventory['ready']
    projection=audit['current_direction04_weighted_slack_slope']
    rank=result['selected_nine_row_rank'];still=result['old_certificate_still_proves_nine_column_infeasibility']
    meaning=('旧证明对新增第4方向的加权响应非零，不能再证明九列模型不可行。选定九行在九列模型中满秩。'
             if not still and rank==9 else
             '新增第4方向对旧证明的精确响应及选定行秩见下方结果；不据此作完整可行性结论。')
    report=f'''# E497：第4方向真实同点JVP完成，当前点已取得九列响应

已有第4方向（左手指接缝姿态梯度）在同一 E470 参数点上的真实 JVP 和完整 CPU 复核完成，全部原生资源已关闭。当前实测列为 **[6,21,9,20,1,13,2,10,4]**；本次没有生成新梯度方向或参数点。

{meaning}尚未检查全部九列与所有原界的联合可行性；真实质量仍为 **163/173**。

## 实测与完整核验

- E496准备先用第4方向历史真实 JVP 回放173指标和5985物理量，{replay['seconds']:.3f}秒通过，原准备进程已退出。历史响应只用于预检，没有移接到当前点。
- 原始梯度归一化符号+1与已有方向正朝向+1分别核对；原始材料 SHA、命名及归一化摘要完整核验，没有改变原23个系数。
- GPU启动前空闲显存及设备：`{inventory['nvidia_stdout'].strip()}`；可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，达到原10240 MiB显存/16 GiB主存门槛。
- 13个当前原始数组与 E470 逐字节相同；9个切向量、3处历史递推和唯一60帧拼接通过。每网络800次场求值。
- 当前173指标及5985物理量响应、全部11970保护侧和13680 OR备选完成主复核及独立读回；旧八列逐项保留，不混入旧锚点响应。

## 对三项已通过保护冲突补了什么信息

E495的九侧证明同时包含六项失败条件，以及三项已通过保护：左臂50–60帧能量上限、嘴部整段能量上限、右指整段能量下限。保持原证明乘子不变，本次第4方向在当前点的加权余量导数为 **{projection:.15g}**，原八列的精确加权响应仍全部为0。

选定九行精确秩为 **{rank}**；独立程序用行分母精确消除后的整数Bareiss行列式复核满秩判断。旧证书是否仍同时消去全部九列：**{still}**。这是对既有证明的新列响应，不是重新求解修正系数或证明九列模型可行。原八列模型的不可行结论仍保留其原适用范围。

以下均为沿既有第4方向正朝向的原生误差导数；负值表示局部一阶误差下降，正值表示上升，不能当作有限步质量改善：

| 原指标 | 当前状态 | 第4方向正朝向误差导数 |
|---|---|---:|
'''
    labels=[('component_mse/gesture_pose/seam/left_fingers','左指接缝姿态误差'),
        ('amplitude_absolute_error/full/0:60/face_temporal_std_coefficients/mouth_jaw','嘴部整段幅度误差'),
        ('amplitude_absolute_error/block/50:60/gesture_pairwise_rms_radians/left_arm','左臂50–60帧幅度误差'),
        ('amplitude_absolute_error/full/0:60/gesture_pairwise_rms_radians/right_fingers','右指整段幅度误差'),
        ('face_range_absolute_error/other_face/min','其他面部最小值误差（活动眼部坐标）')]
    for key,label in labels:
        row=next(r for r in details['native_rows'] if r['metric']==key)
        report+=f"| {label} | {'通过' if row['current_passed'] else '失败'} | {row['plus_derivative']:.15g} |\n"
    report+=f'''
独立读回核验九列的三项已通过保护的能量到原生幅度误差有符号链式关系，以及 `raw_face/27/11` / `eyeLookDownRight` 到原生最小值误差的符号关系。目前上述嘴部整段、末段左臂及右指整段保护仍通过，眼部该项仍失败；本次没有采取实际修正步。

## 资源、边界及下一步

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒、GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒、CPU复核{cpu['CPU_seconds']:.3f}秒；整个实际执行器{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB，原GPU及CPU进程出生时间、退出事实、Job和物理句柄均已核验关闭。

真实质量维持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧和原有增益、退化记录保留。新增的是当前方向信息，没有新参数点、数值求解器调用、训练、默认推理修改或检查点推广，未读 sealed holdout。

下一阶段仅用 CPU 分析九列模型是否能同时满足全部原条件。剩余14个旧方向仍不是当前点响应；没有完整23列当前矩阵，也尚未做当前参数 VJP 伴随一致性检查。旧证书被新方向打破或选定行满秩，都不能说明全部原保护可行，更不能说明真实非线性有限步安全。

证据：[实际结果](actual_outcome_v1.json)、[独立当前输出及全部原界读回](independent_actual_current_point_response_readback_v1.json)、[九列当前矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_v1.json)、[旧证明的新列响应](original_nine_side_certificate_direction04_extension_v1.json)、[独立整数行列式及原生指标追溯](independent_nine_column_extension_readback_v1.json)、[下一CPU范围](next_CPU_nine_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep_report=f'''# E496：已有第4方向CPU准备完成

第4方向同点JVP适配器、执行器和CPU复核已保存，独立读回三处目录索引、三处历史导数索引均为4，原归一化+1和已有方向正朝向+1分别绑定。

历史真实JVP的173/5985解析回放通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及句柄已关闭。没有把历史响应作为当前导数。

资源达标后的独立单例E497已完成。见[第4方向实测及九列响应](../e497_same_point_direction04_20261020/result_summary_zh.md)。

证据：[真实CPU回放](CPU_real_analytic_replay_v1.json)、[独立索引符号读回](independent_direction04_preflight_readback_v1.json)、[资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep_report)
    notice=(f'> **2026-10-20 E497第4方向真实同点JVP与当前九列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '13原始数组逐字节不变，173/5985及全部原保护复核、原生资源闭。'
        f'当前列[6,21,9,20,1,13,2,10,4]，旧九侧证明新列响应{projection:.9g}、选定九行秩{rank}，旧证明仍消去九列={still}。'
        '尚未判断全部九列原界可行性；真实163/173不变，无新点/求解/训练。下一仅CPU联合分析九列。'
        '见[第4方向实测与三项已通过保护响应]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E497第4方向真实同点JVP与当前九列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-497 |' not in raw and raw.count(b'| E-495 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-497 | 同一E470点/已有第4方向真实JVP与当前九列 | 原归一化+1/朝向+1，完整原始/切向量及原界 | 实测{actual["owner_seconds"]:.3f}秒、资源闭；九行秩{rank}，旧证明仍有效={still} | [第4方向与九列响应](../'+NS+'/result_summary_zh.md) | 163/173不变；旧证明新列响应不等于完整可行性或有限步安全 | 已完成，无新点/求解/训练；下一CPU联合分析九列 |',
        f'| E-496 | 第4方向同点JVP符号及CPU准备 | 三处目录/三处响应索引独立核对为4，历史真实回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒、资源闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | 准备不等于当前导数，实测另记E497 | 已完成，E497已实测 |']
    path.write_bytes(raw.replace(b'| E-495 |',(nl.join(rows)+nl).encode('utf8')+b'| E-495 |',1))
    print('Published completed E496/E497 actual ninth current column')


if __name__=='__main__':main()
