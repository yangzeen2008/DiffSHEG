# -*- coding: utf-8 -*-
"""Report the one real reserve candidate, both comparisons and all regressions."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e521_fixed_reserve_candidate_v1 as p
PREP=p.PREP


def main():
    r=p.load('independent_serialized_output_and_original_gates_readback_v1.json')
    out=p.load('actual_outcome_v1.json');gpu=p.load('GPU_worker_result_v1.json');cpu=p.load('CPU_review_v1.json')
    plan=p.load('execution_plan_v1.json');details=p.read(cpu['details_binding']['path'])
    token=p.load('run_consumed_v1.json');inventory=p.read(token['resource_inventory_binding']['path'])
    prep=p.read(PREP+'/CPU_owned_outcome_v1.json');replay=p.read(PREP+'/real_E470_saved_output_replay_v1.json')
    p.require(not out['errors'] and r['full_execution_complete'] and r['actual_point_passed']==out['actual_point_passed'],
              'Complete independently reviewed actual point; acceptance remains a scientific result')
    bind=lambda path:p.c.snapshot(path)['binding'];passed=r['actual_point_passed'];OR=sum(g['passed'] for g in r['OR_groups'])
    next_scope=dict(status='CPU_ONLY_REVIEW_SAVED_RESERVE_CANDIDATE_NO_SECOND_ACTUAL_POINT',
        scope=('CPU-only review the saved passing development case, compare all gains/regressions with E515 and E470, and prepare independent wider-case validation. A single case does not authorize training, promotion or default changes.' if passed else
        'CPU-only analyze saved E521 and E515 actual outputs against the fixed E47013 model, original boundaries and fixed E515 empirical reserves. Rank remaining failed sides and any new failures, compare original and reserve-predicted margins with actual residuals, retain all173 gains/regressions and all original guards. No re-solve, step search, new coefficient, parameter/output point, GPU/AD/training, automatic retry or second actual point.'),
        input_bindings=[bind(p.NS+'/'+n) for n in ('execution_plan_v1.json','actual_outcome_v1.json','CPU_review_v1.json',
            'independent_serialized_output_and_original_gates_readback_v1.json')]+[gpu['raw_binding'],gpu['construction_binding'],cpu['details_binding'],
            plan['E470_details_binding'],plan['E470_output_binding'],plan['E515_details_binding'],plan['E515_output_binding'],
            plan['current_registry_binding'],plan['correction_coefficient_binding'],
            bind('logs/e517_empirical_reserve_protocol_20261020/all11970_original_side_empirical_reserves_v1.json'),
            bind('logs/e517_empirical_reserve_protocol_20261020/all13680_OR_alternative_empirical_reserves_v1.json')],
        actual_point_passed=passed,new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0)
    scope_name='next_CPU_saved_reserve_candidate_analysis_scope_v1.json'
    if (ROOT/p.NS/scope_name).exists():
        p.require(p.load(scope_name)==next_scope,'Existing saved CPU scope matches exactly; no overwrite')
    else:p.save(scope_name,next_scope)
    meaning=('本次单一开发案例通过全部原守卫。尚无独立跨案例验证，不推广检查点，不改变默认推理，不启动训练。' if passed else
             '本次真实点仍未通过全部原守卫。加入经验储备后的线性可行候选没有转化为完整真实通过；保留结果，不自动缩步、重求系数或再测第二点。')
    report=f'''# E521：固定经验储备候选的真实网络点验证完成

**{meaning}**

| 原验收项目 | E470实际起点 | E515已有修正点 | E521本次真实候选 |
|---|---:|---:|---:|
| 原生指标 | 163/173 | 169/173 | {r['passed_native173']}/173 |
| 原区域 | 38/42 | 40/42 | {r['passed_canonical42']}/42 |
| 原下限 | 1439/1440 | 1440/1440 | {r['passed_floor1440']}/1440 |
| 原物理失败侧 | 11 | 4 | {len(r['all_failed_physical_sides'])} |
| 原OR组 | 7/7 | 7/7 | {OR}/7 |

173指标、42区域、1440下限、5985物理量、11970精确原侧及7组OR的13680备选均完整复核。原科学上限和容差0不变，执行完整与科学通过分开记录。

## 本次实际验证了什么

E519给出的固定候选，在保存的E470十三列仿射模型内能够满足原条件，以及额外扣除E515已观测不利预测误差后的条件。其13个系数和Float64序列化已精确、独立验收。本轮只测试这一候选，没有再求解、调整步长或补测方向。

实际构造先复现并核验E470原始参数字节，再按固定顺序叠加13方向Float64乘积和顺序和。**E515只用于比较，未作为参数起点，也没有被再加一次修正。** 全部原始图SHA、命名摘要、归一化摘要、文件身份和8个B1缓冲通过核验。

四网络各800次场求值，完成4个窗口和60个唯一提交帧。13个真实输出数组先持久化保存，再完成源对象/参数/版本/执行状态恢复及CPU复核。独立检查全部掩码、历史递推、拼接、构造收据和原守卫。

## 相对E515的全部收益与退化

原4项未通过指标中解决 **{len(r['E515_resolved_failed_metrics'])}项**；原169项通过指标保留 **{len(r['E515_original169_passed_metrics_retained'])}项**，新增失败 **{len(r['E515_newly_failed_metrics'])}项**。全部173项数值变差 **{len(r['all173_numeric_worsenings_from_E515'])}项**，即使仍通过也完整记录。

相对E470：解决原10项失败中的{len(r['E470_resolved_failed_metrics'])}项，保留原163项通过中的{len(r['E470_original163_passed_metrics_retained'])}项，新增失败{len(r['E470_newly_failed_metrics'])}项；数值变差{len(r['all173_numeric_worsenings_from_E470'])}项。

| 本次未通过原生指标 | E515实际值 | E521实际值 | 原上限 |
|---|---:|---:|---:|
'''
    for row in r['all173_actual_changes_from_E515']:
        if not row['actual_passed']:
            report+='| {} | {:.12g} | {:.12g} | {:.12g} |\n'.format(row['metric'],row['E515_value'],row['actual_value'],row['original_cap'])
    if r['passed_native173']==173:report+='| 无 | — | — | — |\n'
    report+='''
| 本次未通过原物理侧 | 原条件 | 实际越界量 |
|---|---|---:|
'''
    for row in r['all_failed_physical_sides']:
        report+='| {} | {} | {:.12g} |\n'.format(row['original_side_index'],row['key'],row['excess'])
    if not r['all_failed_physical_sides']:report+='| 无 | — | — |\n'
    report+=f'''
全部5985物理量的真实值与E470当前列、固定新系数的仿射预测逐项保存并独立重算。最大绝对残差诊断{r['maximum_absolute_primitive_affine_residual']:.12g}含不同物理单位，不能当作统一质量分数或纯Hessian测量。参数乘加与网络非线性尚未分离。

## E520启动准备与资源关闭

同一真实评估器回放已有E470和E515输出，173原生值、5985物理量和全部原保护记录分别完全一致。E515的173项自比较变化全部为零。原生命周期、确定性设置、环境、时间/资源门槛和恢复清理链路经独立启动审核保持。

启动资源记录：`{inventory['nvidia_stdout'].strip()}`，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB。实际执行全程{out['owner_seconds']:.3f}秒，GPU工作{gpu['GPU_worker_seconds']:.3f}秒，CPU复核{cpu['CPU_seconds']:.3f}秒，CUDA峰值分配{gpu['CUDA_peak_allocated_bytes']/(1<<30):.3f} GiB。

准备CPU、GPU、实际复核CPU原进程、Job及物理句柄均独立核验关闭；源模型对象和值、版本与执行状态恢复通过。本轮一个新实际参数点、一次前向，0个新系数提案、0次求解/JVP/VJP/优化器更新，未训练、修改默认推理、推广检查点、改论文或读取sealed holdout。

## 下一步边界

下一步仅使用已有实际输出进行CPU分析，{'准备独立跨案例验证' if passed else '逐侧比较经验储备、预测余量与实际残差，判断本次是否覆盖了旧点不利误差，以及剩余失败发生在哪里'}。不自动启动另一个真实点。

证据：[执行结果](actual_outcome_v1.json)、[实际参数构造](fixed_parameter_construction_receipt_v1.json)、[完整原生和物理验收](actual_native_and_physical_all_original_gates_v1.json)、[独立原界与双基线读回](independent_serialized_output_and_original_gates_readback_v1.json)、[CPU复核](CPU_review_v1.json)、[下一CPU范围](next_CPU_saved_reserve_candidate_analysis_scope_v1.json)。
'''
    def write(path,value):
        if (ROOT/path).exists():
            p.require((ROOT/path).read_text(encoding='utf8')==value,'Existing partial publication matches exactly: '+path)
            return
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(value)
    write(p.NS+'/result_summary_zh.md',report)
    write(PREP+'/result_summary_zh.md',f'''# E520：固定经验储备候选的原流程接线和双已有输出回放完成

已有E470和E515输出通过同一真实评估器回放，全部173指标、5985物理量及原守卫精确一致。E515的169/173、40/42、1440/1440、4个物理失败侧完整保留，173项自比较均为零。

独立审核通过原环境、确定性、原生命周期AST、固定E519系数与E470字节起点。CPU准备{prep['owner_seconds']:.3f}秒，峰值主存{prep['peak_RSS_bytes']/(1<<20):.2f} MiB，原进程/Job/句柄均关闭。资源达标后E521已执行，见[本次真实结果](../e521_fixed_reserve_candidate_20261020/result_summary_zh.md)。
''')
    notice=(f'> **2026-10-20 E521经验储备候选真实验证完成**：实际{r["passed_native173"]}/173、{r["passed_canonical42"]}/42、{r["passed_floor1440"]}/1440、{OR}/7 OR，物理失败{len(r["all_failed_physical_sides"])}侧；'
        f'相对E515解决{len(r["E515_resolved_failed_metrics"])}项失败，保留{len(r["E515_original169_passed_metrics_retained"])}项原通过，新失败{len(r["E515_newly_failed_metrics"])}项；全部数值退化保留。'
        f'单点科学通过={passed}，完整独立读回与资源清理通过；0求解/新AD/训练，无第二点。下一仅CPU分析已有输出。见[本次真实验证]({{link}})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E521经验储备候选真实验证完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-521 |' not in raw and raw.count(b'| E-519 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    rows=[f'| E-521 | 固定经验储备候选真实单点 | E470字节起点/固定13系数/800场，全量原界及E515比较 | {r["passed_native173"]}/173、{r["passed_canonical42"]}/42、{r["passed_floor1440"]}/1440，物理失败{len(r["all_failed_physical_sides"])}，资源闭 | [实际结果](../'+p.NS+f'/result_summary_zh.md) | 单例科学通过={passed}；非泛化/训练准入 | 下一仅CPU已有输出分析，禁止第二点 |',
        '| E-520 | 固定经验储备真实流程准备 | 原生命周期/环境独立复核，E470与E515真实输出回放 | 173/5985/原界各自精确一致，E515自比较全零，资源闭 | [准备与双回放](../'+PREP+'/result_summary_zh.md) | 回放无模型或新参数点 | E521已实测 |']
    path.write_bytes(raw.replace(b'| E-519 |',(nl.join(rows)+nl).encode('utf8')+b'| E-519 |',1))
    print(json.dumps(dict(status='PUBLISHED_E520_E521',actual_point_passed=passed,passed_native173=r['passed_native173'])))


if __name__=='__main__':main()
