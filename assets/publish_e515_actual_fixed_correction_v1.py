# -*- coding: utf-8 -*-
"""Publish the real fixed correction with every original gate and both baselines."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
NS='logs/e515_fixed_correction_20261020';PREP='logs/e514_fixed_correction_pipeline_20261020'


def read(path):return json.loads((ROOT/path).read_bytes())


def binding(path):
    raw=(ROOT/path).read_bytes()
    return dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(path,text):
    with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)


def main():
    r=read(NS+'/independent_serialized_output_and_original_gates_readback_v1.json')
    out=read(NS+'/actual_outcome_v1.json');gpu=read(NS+'/GPU_worker_result_v1.json');cpu=read(NS+'/CPU_review_v1.json')
    plan=read(NS+'/execution_plan_v1.json');details=read(cpu['details_binding']['path'])
    replay=read(PREP+'/real_E470_saved_output_replay_v1.json')
    token=read(NS+'/run_consumed_v1.json');inventory=read(token['resource_inventory_binding']['path'])
    assert not out['errors'] and r['full_execution_complete'] and r['actual_point_passed']==out['actual_point_passed']
    passed=r['actual_point_passed'];OR=sum(g['passed'] for g in r['OR_groups'])
    next_scope=dict(status='CPU_ONLY_REVIEW_SAVED_ACTUAL_FIXED_CORRECTION_NO_SECOND_POINT',
        scope=('CPU-only audit the saved passing development case, quantify every gain/regression against E470 and E346, and design independent wider-case validation. This single case does not authorize training, checkpoint promotion or default changes.' if passed else
               'CPU-only analyze this saved failed fixed correction and the current-affine predictions, rank exact original failed-side residuals versus their predicted positive margins, preserve all gains/regressions and determine whether parameter construction or finite nonlinear response needs further evidence. Do not automatically retry, rescale, choose a new step, re-solve, construct another parameter/output point or launch GPU/AD/training.'),
        input_bindings=[binding(NS+'/actual_outcome_v1.json'),binding(NS+'/CPU_review_v1.json'),
            binding(NS+'/independent_serialized_output_and_original_gates_readback_v1.json'),gpu['raw_binding'],gpu['construction_binding'],
            cpu['details_binding'],binding(NS+'/execution_plan_v1.json'),plan['E470_details_binding'],
            plan['E470_output_binding'],plan['current_registry_binding'],plan['correction_coefficient_binding']],
        actual_point_passed=passed,passed_native173=r['passed_native173'],new_GPU_calls=0,new_parameter_points=0,
        new_solver_calls=0,optimizer_updates=0)
    write(NS+'/next_CPU_saved_fixed_correction_analysis_scope_v1.json',json.dumps(next_scope,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    meaning=('本次单一开发案例已通过全部原守卫；尚未进行独立跨案例验证，不能据此推广检查点或宣称泛化改善。' if passed else
             '本次真实点未通过全部原守卫，保存的一阶可行性没有转化为完整有限步通过。该点不予推广，也没有缩放、修补或自动重跑。')
    report=f'''# E515：固定十三方向修正点真实前向与完整原条件复核

实际新参数点已从核验后的 E470 参数字节出发，按固定十三系数构造并完成一次真实前向。独立读回确认执行完整、原模型源状态恢复及GPU/CPU资源关闭。

**{meaning}**

| 原验收项目 | E470真实起点 | E515真实修正点 |
|---|---:|---:|
| 原生指标 | 163/173 | {r['passed_native173']}/173 |
| 原区域 | 38/42 | {r['passed_canonical42']}/42 |
| 原下限 | 1439/1440 | {r['passed_floor1440']}/1440 |
| 原物理侧失败数 | 11 | {len(r['all_failed_physical_sides'])} |
| 原OR组 | 7/7 | {OR}/7 |

全部173原生指标、42区域、1440下限、5985物理量、11970精确保护侧，以及7组OR/13680个备选均复核，原界和科学容差0不变。执行成功与科学通过分开记录，未用指标通过数代替完整验收。

## 实际参数与执行证据

- 先按原顺序重建E470，再核对原构造收据和实际参数字节摘要；然后叠加固定13方向 `[6,21,9,20,1,13,2,10,4,22,0,16,3]` 的Float64乘积与顺序和。没有将修正合并进旧E461系数来替代起点。
- 原始归一化符号、命名布局、13个原始图完整SHA、命名摘要、归一化摘要和文件身份通过；全部8个B1缓冲区未变，修正后实际临时参数摘要独立读回。
- 四网络各800次场求值、4个窗口、60个唯一提交帧完成；13个真实输出数组完整落盘。掩码、三处生成历史递推和提交拼接独立逐字节检查通过。
- 源模型参数、缓冲、对象、版本、执行状态及RNG恢复核验通过。没有新JVP、VJP、优化器更新、训练或检查点输出。

E514启动前使用同一真实原生复核函数，对已保存的真实E470输出进行重放：{replay['seconds']:.3f}秒，173原生值、5985物理值和全部原保护记录与原结果完全一致；没有模拟模型、回调替身或新网络调用。

## 改善与退化完整保留

相对E470的10项失败原生指标，**{len(r['E470_resolved_failed_metrics'])}项转为通过**；原163项通过指标保留 **{len(r['E470_original163_passed_metrics_retained'])}项**，新增失败 **{len(r['E470_newly_failed_metrics'])}项**。全部173项中数值变差 **{len(r['all173_numeric_worsenings_from_E470'])}项**，无论是否越界均保留。

相对原E346的26项失败目标，{len(r['original_failed26_targets_resolved'])}项通过；原147项通过指标保留{len(r['original147_passing_guards_retained'])}项，新失败{len(r['new_failed_original_passing_guards'])}项；全部173项数值变差{len(r['all173_numeric_worsenings_from_E346'])}项。

| 未通过的原生指标 | E470值 | E515实际值 | 原上限 |
|---|---:|---:|---:|
'''
    failures=[row for row in r['all173_actual_changes_from_E470'] if not row['actual_passed']]
    for row in failures:
        report+='| {} | {:.12g} | {:.12g} | {:.12g} |\n'.format(row['metric'],row['E470_value'],row['actual_value'],row['original_cap'])
    if not failures:report+='| 无 | — | — | — |\n'
    report+='''
| 未通过的精确原物理侧 | 原条件 | 实际越界量 |
|---|---|---:|
'''
    for row in r['all_failed_physical_sides']:
        report+='| {} | {} | {:.12g} |\n'.format(row['original_side_index'],row['key'],row['excess'])
    if not r['all_failed_physical_sides']:report+='| 无 | — | — |\n'
    report+=f'''
## 预测边界和下一步

全部5985项实际物理量与E470当前十三列、固定Float64系数的仿射预测逐项比较并独立复算。最大绝对残差诊断为{r['maximum_absolute_primitive_affine_residual']:.12g}，不同物理量单位不同，不能作为统一质量分数。该差异包括参数乘加舍入和网络有限步非线性，没有认证为纯Hessian或单一根因。

实际输出相对E470的最大坐标变化为{r['actual_E470_maximum_output_coordinate_change']:.12g}；这是实际输出变化，不是旧E463代理误差。本次复核没有引用旧E463输出作为新修正点的预测。

下一步只分析已有真实输出、逐项原界余量及预测残差，{'准备独立跨案例验证方案' if passed else '定位哪些原条件在有限步中偏离正预测余量'}；不自动生成第二个点、缩步重跑或启动训练。

## 资源与记录

实际执行器总计{out['owner_seconds']:.3f}秒，GPU worker{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒；CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB。启动时显存与主存原门槛达标；原GPU/CPU进程、Job、物理句柄均独立核验关闭。

本轮只有一个新真实参数点、一次前向，无数值求解、新梯度、参数更新、训练、默认推理修改、检查点推广、论文正文修改或sealed holdout读取。

证据：[实际执行](actual_outcome_v1.json)、[真实参数构造](fixed_parameter_construction_receipt_v1.json)、[实际原生与物理量复核](actual_native_and_physical_all_original_gates_v1.json)、[独立全部原条件读回](independent_serialized_output_and_original_gates_readback_v1.json)、[CPU结果](CPU_review_v1.json)、[下一CPU分析范围](next_CPU_saved_fixed_correction_analysis_scope_v1.json)。
'''
    write(NS+'/result_summary_zh.md',report)
    write(PREP+'/result_summary_zh.md',f'''# E514：完整单修正点执行器与真实E470重放通过

真实保存E470输出经原生指标和物理量复核函数重放，{replay['seconds']:.3f}秒，173指标和5985物理量及全部原条件与旧记录完全一致。原环境、确定性配置、预算、资源停止与清理链路保持；独立启动审核通过，CPU资源关闭。未使用模型或回调替身。

资源达标后独立E515真实单例已执行，见[实际结果与全部原条件](../e515_fixed_correction_20261020/result_summary_zh.md)。
''')
    notice=(f'> **2026-10-20 E515固定13方向真实修正点完成**：实际{r["passed_native173"]}/173、{r["passed_canonical42"]}/42、{r["passed_floor1440"]}/1440、{OR}/7 OR，物理失败{len(r["all_failed_physical_sides"])}侧；'
        f'相对E470解决{len(r["E470_resolved_failed_metrics"])}项失败、保留{len(r["E470_original163_passed_metrics_retained"])}项原通过、新增失败{len(r["E470_newly_failed_metrics"])}项，全部数值退化保留。'
        f'原参数字节起点、固定系数、800场/13输出、独立全部原界及资源清理通过；单例科学验收={passed}。'
        '无训练/默认变更/自动重试；下一仅CPU分析现存实际输出与当前仿射残差。见[实际修正点完整结果]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E515固定13方向真实修正点完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-515 |' not in raw and raw.count(b'| E-513 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-515 | 固定13方向/E470字节起点真实修正 | 单点前向/800场/13数组，完整原173/42/1440/11970/7OR | {r["passed_native173"]}/173、{r["passed_canonical42"]}/42、{r["passed_floor1440"]}/1440，物理失败{len(r["all_failed_physical_sides"])}，资源闭 | [真实结果与原界](../'+NS+f'/result_summary_zh.md) | 单例科学验收={passed}，非训练或泛化准入 | 下一仅CPU保存结果分析，无自动第二点 |',
        f'| E-514 | 完整单点前向链路准备 | 真实保存E470输出重放、原生命周期AST复核 | 173/5985及原界一致，{replay["seconds"]:.3f}秒，资源闭 | [准备与重放](../'+PREP+'/result_summary_zh.md) | 重放不是新模型输出 | E515已实测 |']
    path.write_bytes(raw.replace(b'| E-513 |',(nl.join(rows)+nl).encode('utf8')+b'| E-513 |',1))
    print(json.dumps(dict(status='PUBLISHED_E514_E515_ACTUAL_FIXED_CORRECTION',passed=passed,passed_native173=r['passed_native173'])))


if __name__=='__main__':main()
