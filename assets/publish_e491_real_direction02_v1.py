# -*- coding: utf-8 -*-
"""Publish completed E490 preparation and E491 real seventh-column evidence."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e491_same_point_direction02_20261020'
PREP='logs/e490_existing_direction02_preparation_20261020'


def main():
    read=lambda path:json.loads((ROOT/path).read_bytes())
    result=read(NS+'/seven_current_columns_comparison_result_v1.json')
    audit=read(NS+'/independent_seven_column_extension_readback_v1.json')
    actual=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json')
    cpu=read(NS+'/CPU_review_v1.json');replay=read(PREP+'/CPU_real_analytic_replay_v1.json')
    token=read(NS+'/run_consumed_v1.json');inventory=read(token['resource_inventory_binding']['path'])
    details=read(cpu['details_binding']['path'])
    assert not actual['errors'] and inventory['ready']
    projection=audit['current_direction02_weighted_slack_slope']
    rank=result['selected_seven_row_rank'];still=result['old_certificate_still_proves_seven_column_infeasibility']
    meaning=('旧证明对新增第2列的加权响应非零，不能再证明七列模型不可行。选定七行在七列模型中满秩。'
             if not still and rank==7 else
             '新增第2列对旧证明的精确响应及选定行秩见下方结果；不据此作完整可行性结论。')
    report=f'''# E491：第2方向真实同点JVP完成，当前点已取得七列响应

已有第2方向（左手指内部姿态梯度）在同一 E470 参数点上的真实 JVP 和完整 CPU 复核完成，全部原生资源已关闭。当前实测列为 **[6,21,9,20,1,13,2]**；本次没有生成新梯度方向或参数点。

{meaning}尚未检查全部七列与所有原界的联合可行性；真实质量仍为 **163/173**。

## 实测与完整核验

- E490准备先用第2方向历史真实 JVP 回放173指标和5985物理量，{replay['seconds']:.3f}秒通过，原准备进程已退出。历史响应只用于预检，没有移接到当前点。
- 原始梯度归一化符号+1与已有方向正朝向+1分别核对；原始材料 SHA、命名及归一化摘要完整核验，没有改变原23个系数。
- GPU启动前空闲显存及设备：`{inventory['nvidia_stdout'].strip()}`；可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB，达到原10240 MiB显存/16 GiB主存门槛。
- 13个当前原始数组与 E470 逐字节相同；9个切向量、3处历史递推和唯一60帧拼接通过。每网络800次场求值。
- 当前173指标及5985物理量响应、全部11970保护侧和13680 OR备选完成主复核及独立读回；旧六列逐项保留，不混入旧锚点响应。

## 对已通过左臂保护冲突补了什么信息

E489的七侧证明同时包含六项失败条件和一项已通过的左臂30–40帧能量上限。保持原证明乘子不变，本次第2方向在当前点的加权余量导数为 **{projection:.15g}**，原六列的精确加权响应仍全部为0。

选定七行精确秩为 **{rank}**；独立程序以5040项行列式展开复核满秩判断。旧证书是否仍同时消去全部七列：**{still}**。这是对既有证明的新列响应，不是重新求解修正系数或证明七列模型可行。原六列模型的不可行结论仍保留其原适用范围。

以下均为沿既有第2方向正朝向的原生误差导数；负值表示局部一阶误差下降，正值表示上升，不能当作有限步质量改善：

| 原指标 | 当前状态 | 第2方向正朝向误差导数 |
|---|---|---:|
'''
    labels=[('component_mse/gesture_pose/interior/left_fingers','左指内部姿态误差'),
        ('amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/left_arm','左臂30–40帧幅度误差'),
        ('amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/right_arm','右臂30–40帧幅度误差'),
        ('face_range_absolute_error/other_face/min','其他面部最小值误差（活动眼部坐标）')]
    for key,label in labels:
        row=next(r for r in details['native_rows'] if r['metric']==key)
        report+=f"| {label} | {'通过' if row['current_passed'] else '失败'} | {row['plus_derivative']:.15g} |\n"
    report+=f'''
独立读回核验七列的左臂及右臂能量到原生幅度误差链式关系，以及 `raw_face/27/11` / `eyeLookDownRight` 到原生最小值误差的符号关系。目前左臂该保护仍通过，右臂和眼部该项仍失败；本次没有采取实际修正步。

## 资源、边界及下一步

实际 JVP及末尾核验{gpu['actual_JVP_seconds']:.3f}秒、GPU worker全程{gpu['GPU_worker_seconds']:.3f}秒、CPU复核{cpu['CPU_seconds']:.3f}秒；整个实际执行器{actual['owner_seconds']:.3f}秒。CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB，原GPU及CPU进程出生时间、退出事实、Job和物理句柄均已核验关闭。

真实质量维持 **163/173、38/42区域、1439/1440下限、7/7 OR**，11项物理失败侧和原有增益、退化记录保留。新增的是当前方向信息，没有新参数点、数值求解器调用、训练、默认推理修改或检查点推广，未读 sealed holdout。

下一阶段仅用 CPU 分析七列模型是否能同时满足全部原条件。剩余16个旧方向仍不是当前点响应；没有完整23列当前矩阵，也尚未做当前参数 VJP 伴随一致性检查。旧证书被新方向打破或选定行满秩，都不能说明全部原保护可行，更不能说明真实非线性有限步安全。

证据：[实际结果](actual_outcome_v1.json)、[独立当前输出及全部原界读回](independent_actual_current_point_response_readback_v1.json)、[七列当前矩阵](admitted_same_E470_current_columns06_21_09_20_01_13_02_v1.json)、[旧证明的新列响应](original_seven_side_certificate_direction02_extension_v1.json)、[独立5040项展开及原生指标追溯](independent_seven_column_extension_readback_v1.json)、[下一CPU范围](next_CPU_seven_current_column_feasibility_scope_v1.json)。
'''
    with (ROOT/NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    prep_report=f'''# E490：已有第2方向CPU准备完成

第2方向同点JVP适配器、执行器和CPU复核已保存，独立读回三处目录索引、三处历史导数索引均为2，原归一化+1和已有方向正朝向+1分别绑定。

历史真实JVP的173/5985解析回放通过，{replay['seconds']:.3f}秒、峰值{replay['peak_RSS_bytes']/(1<<20):.2f} MiB；原CPU进程、Job及句柄已关闭。没有把历史响应作为当前导数。

资源达标后的独立单例E491已完成。见[第2方向实测及七列响应](../e491_same_point_direction02_20261020/result_summary_zh.md)。

证据：[真实CPU回放](CPU_real_analytic_replay_v1.json)、[独立索引符号读回](independent_direction02_preflight_readback_v1.json)、[资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/PREP/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(prep_report)
    notice=(f'> **2026-10-20 E491第2方向真实同点JVP与当前七列完成**：实测{actual["owner_seconds"]:.3f}秒，'
        '13原始数组逐字节不变，173/5985及全部原保护复核、原生资源闭。'
        f'当前列[6,21,9,20,1,13,2]，旧七侧证明新列响应{projection:.9g}、选定七行秩{rank}，旧证明仍消去七列={still}。'
        '尚未判断全部七列原界可行性；真实163/173不变，无新点/求解/训练。下一仅CPU联合分析七列。'
        '见[第2方向实测与已通过左臂保护响应]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E491第2方向真实同点JVP与当前七列完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-491 |' not in raw and raw.count(b'| E-489 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-491 | 同一E470点/已有第2方向真实JVP与当前七列 | 原归一化+1/朝向+1，完整原始/切向量及原界 | 实测{actual["owner_seconds"]:.3f}秒、资源闭；七行秩{rank}，旧证明仍有效={still} | [第2方向与七列响应](../'+NS+'/result_summary_zh.md) | 163/173不变；旧证明新列响应不等于完整可行性或有限步安全 | 已完成，无新点/求解/训练；下一CPU联合分析七列 |',
        f'| E-490 | 第2方向同点JVP符号及CPU准备 | 三处目录/三处响应索引独立核对为2，历史真实回放 | 173/5985通过，CPU{replay["seconds"]:.3f}秒、资源闭 | [准备与真实回放](../'+PREP+'/result_summary_zh.md) | 准备不等于当前导数，实测另记E491 | 已完成，E491已实测 |']
    path.write_bytes(raw.replace(b'| E-489 |',(nl.join(rows)+nl).encode('utf8')+b'| E-489 |',1))
    print('Published completed E490/E491 actual seventh current column')


if __name__=='__main__':main()
