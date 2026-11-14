# -*- coding: utf-8 -*-
"""Publish verified first-case input/guard adapters and preserve two CPU stops."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e523_cross_clip_contract_r3 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    audit=p.read(p.NS+'/independent_reference_bounds_and_separated_inputs_v1.json')
    replay=p.read(result['replay_binding']['path']);adapter=p.read(result['adapter_binding']['path'])
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    for k in ('adapter_binding','replay_binding','contract_binding'):p.verify(result[k])
    p.c.require(audit['all173_reference_minima_exact'] and audit['all5985_physical_topology_checked']
        and audit['all11970_saved_actual_sides_pass'] and audit['first_generation_has_no_GT']
        and len(audit['failed_CPU_attempts_preserved'])==2 and not audit['GPU_execution_ready']
        and not audit['new_case_reference_outputs_exist'],'Independent adapter/replay completion, no new-case result or GPU readiness')
    for k in ('new_GPU_calls','new_model_calls','new_parameter_points','new_output_points','new_solver_calls','new_coefficients','optimizer_updates'):
        p.c.require(result[k]==0,'No current new inference/solve: '+k)
    original=p.read('logs/e521_fixed_reserve_candidate_20261020/execution_plan_v1.json')
    for row in original['sources']+original['protected']+original['small_inputs']:p.c.verify(row)
    exits=[]
    namespaces=['logs/e523_cross_clip_adapter_and_contract_20261020','logs/e523_cross_clip_adapter_and_contract_20261020_r2',p.NS]
    for ns in namespaces:
        o=p.read(ns+'/CPU_owned_outcome_v1.json');p.c.require(o['resources_closed'] and p.closed(o['owned_cleanup']),'Every CPU attempt closed')
        proc=o['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    bind=lambda path:p.c.snapshot(path)['binding'];inputs={b['path']:b for b in plan['input_bindings']}
    for path in [p.NS+'/'+n for n in ('CPU_plan_v1.json','CPU_result_v1.json','CPU_owned_outcome_v1.json',
        'all8_case_adapter_and_first_separated_inputs_v1.json','first_case_generation_inputs_v1.npz','first_case_scoring_only_GT_v1.npz',
        'compiled_from_saved_real_B1_CFM_reference_contract_v1.json','real_saved_reference_and_E521_full_replay_v1.json',
        'independent_reference_bounds_and_separated_inputs_v1.json')]:inputs[path]=bind(path)
    for path in ('assets/audit_e523_cross_clip_contract_v1.py','assets/execute_e521_fixed_reserve_candidate_v1.py',
        'assets/fixed_E470_affine_correction_e513_v1.py','assets/probe_e296_finite_points_v1.py',
        'assets/development_sampling_owned_job_construction_v1.py'):inputs[path]=bind(path)
    scope=dict(status='CPU_ONLY_BUILD_FIRST_CROSS_CLIP_TRIPLET_EXECUTOR_AND_INDEPENDENT_PREFLIGHT',
        input_bindings=list(inputs.values()),first_case=adapter['first_case_routed'],
        generation_inputs_binding=adapter['generation_binding'],scoring_only_inputs_binding=adapter['scoring_only_binding'],
        adapter_source_binding=bind('assets/cross_clip_contract_e523_v1.py'),saved_reference_replay_binding=result['replay_binding'],
        first_actual_case='1_wayne_0_89_89/144123/cold_start_first60',
        scope='CPU-only build and independently preflight the first three-point actual executor. Use strict GT-free first inputs for original case_features and separate GT only in scoring. Fresh unmoved DoubleE9/B1 and original fixed E296 CFM points must each produce their own new-case output; close/restore each GPU phase and bind both references before a CPU case-local contract is compiled. Then exactly the fixed E521 parameter bytes, with original full SHA/normalization and restoration, may be evaluated on the same new input/seed. Never substitute old Scott or historical branch50 generated outputs. Freeze per-case native173 minima rule before any reference collection; direct native gates and physical guards both mandatory. Retain new-case binary64 boundary equivalence as unresolved unless actually audited. One shared deadline/STOP across reference phases, CPU contract handoff, candidate and final CPU/independent review; no second input case, refit, clipping, step search, derivative, optimizer, training, promotion or sealed outputs. This scope builds CPU readiness only, does not itself consume GPU; existing user time authorization remains retained for later resource-gated actual entry.',
        proposed_owner_seconds=2100,proposed_phase_caps=dict(B1_GPU_worker=420,B1_watchdog=450,CFM_GPU_worker=420,CFM_watchdog=450,
            reference_contract_CPU=60,reference_contract_watchdog=90,E521_GPU_worker=780,E521_watchdog=810,final_CPU=120,final_CPU_watchdog=150,final_cleanup_reserve=150),
        proposed_budget_sum_check='450+450+90+810+150+150=2100, not an executed timing guarantee',
        resource_gates=dict(minimum_GPU_free_MiB=10240,minimum_host_available_GiB=16,maximum_one_phase_worker_RSS_bytes=8<<30),
        first_new_case_native_or_physical_bounds_precomputed=False,future_actual_triplet_executor_implemented=False,
        current_stage_GPU_authorized=False,remaining_seven_cases_auto_authorized=False,
        new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0)
    p.save('next_CPU_first_triplet_executor_preparation_scope_v1.json',scope)
    report=f'''# E523：首个跨片段案例的输入适配与案例门槛编译器已完成CPU验证

已实现并验证两项真实准备工作：**生成输入与评分GT分离的适配器**，以及**从各案例新B1/原CFM配对参考计算门槛的编译器**。用已有真实B1、CFM和E521输出回放后，173个原门槛逐项一致，E521的5985个实际物理量全部一致，173/173、42/42、1440/1440、7/7 OR通过判定保持。

首个新片段的模型输出还没有生成；跨片段GPU验证尚未开始。本轮只做CPU输入/公式准备，没有模型调用、参数点、系数求解或训练。

## 输入和GT明确分离

- 固定首例 `1_wayne_0_89_89/144123/cold_start_first60`，原val缓存123–126窗，源帧[100,160)评分、[100,164)可见支持。
- 原16字段包按原来源/前四窗切为8字段生成输入：audio、Mel、HuBERT、speaker及四项原统计；其中没有GT、target或truth字段。
- 评分GT另存，保留64帧，仅60个唯一提交帧参与评分。它不会传入生成特征或前缀。
- 全部四片×两种子的8条适配路由都调用原 `case_features` 在CPU上核验：Mel/HuBERT逐字节一致，speaker保持原0基值、one-hot维数沿用原配置30，长度34。
- 新视图将已经切片的来源路由为0，保持原四窗冷启动/各自生成20帧历史。原始来源ID和缓存索引仍在单独清单中。
- 首例生成/评分文件独立落盘并逐字节回读；独立程序直接解析NPZ/NPY再次确认。

## 案例门槛编译与已有真实回放

每个新案例在实际生成B1和原固定CFM参考后，对全部原173个误差键取两者最小值，容差0；公式和键集合事先固定。物理门槛仍覆盖5985量、11970侧、42区域、1440下限、7组OR/13680备选。

本轮把原真实B1/CFM已保存输出重新交给原 `compute_rollout_objectives` 和 `profile`，全部原指标值精确复现；编译出的173项cap精确复现原双参考门槛。再回放E521真实输出，全部原生profile、5985物理量及完整通过判定精确复现。

| 回放/复核项目 | 结果 |
|---|---:|
| 原B1/CFM全指标值 | 精确一致 |
| 173个双参考门槛 | 173/173精确一致 |
| E521真实物理值 | 5985/5985精确一致 |
| E521原生指标/区域/下限 | 173/173、42/42、1440/1440 |
| E521物理失败侧/OR | 0侧、7/7 |
| 八条来源/种子适配路由 | 全部通过 |

旧Scott局部线性分析还保留两项更严格的**预测限制**：嘴部接缝重建与右指接缝速度。新案例不能继承这两个Scott数值。编译器在回放中使用原173科学cap，两处物理MSE上界因此与旧局部模板不同，另5983个物理量的上下界和全部OR/42区域/1440下限均精确一致。旧Scott文件、原验收及E521通过证据没有改写，E521此前已通过那两条更严限制。

直接原生173项仍是必需的有限点判定。平方能量、范围和原生浮点算子在边界上的全局等价尚未认证，不能用物理表达单独替代原生门；未来必须同时检查两者，任何不一致都保留并停止科学准入。

## 两次CPU停止与接线修正

第一版完成输入适配后，导入 `rollout_objectives` 经 `datasets.__init__` 进入MMCV环境探测，试图调用hipconfig，被禁止子进程的守卫停止。我漏接了原E376/E520流程使用的 `physical_leaves` 入口。第二版恢复原已绑定物理源码叶加载；随后旧回放GT仍含四来源，触发原单案例shape检查。我再按原评估器的第0来源规则明确取[0:1,:64]评分域。

第三版在新目录完成，物理数学帮助模块从第一版起未改；守卫、原界和数值容差未放宽。两次停止目录、源码、stderr及资源清理回执全部保留，不冒充成功或GPU失败；三次原CPU进程、Job及物理句柄均独立核验关闭。没有重跑任何网络实测。

## 下一步剩余工作

需要接好首例B1→原CFM→固定E521的真实执行器：两个新参考独立前向、每阶段源状态恢复/关闭、新参考到CPU门槛编译的绑定交接、固定候选前向及最后完整CPU/独立验收。新Wayne案例的具体173数值门槛必须等两个新参考输出后才能产生；当前保存的编译合同是旧真实数据上的回放件，不能当成新案例合同。

已固定下一CPU准备范围和拟议35分钟共享预算：两个参考各450秒watchdog，参考合同CPU90秒，E521阶段810秒，最终CPU150秒，最终清理预留150秒，合计2100秒。预算只是执行器准备输入，尚未做新三阶段共享时钟/STOP验收，不保证实测一定完成。沿用空闲显存10240 MiB/可用主存16 GiB门槛，现有时间授权保留。

当前 `GPU_execution_ready=false`。下一阶段只构建和独立预检首例执行器，不自动启动其余7例；不根据结果改系数、选片、缩步或训练。这四条val已有历史开发暴露，不能称为未见独立测试。

## 资源与原件

'''
    report+=f'''成功CPU worker {result['CPU_seconds']:.3f}秒，守护{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB。三次CPU资源均已关闭。当前真实质量仍为173/173单一调参案例；本轮0GPU、0模型调用、0新参数/输出点、0新系数或求解、0训练，论文正文和默认推理保持原样。

证据：[8条输入适配与首例文件](all8_case_adapter_and_first_separated_inputs_v1.json)、[原B1/CFM合同回放件](compiled_from_saved_real_B1_CFM_reference_contract_v1.json)、[真实输出完整回放](real_saved_reference_and_E521_full_replay_v1.json)、[独立边界与输入读回](independent_reference_bounds_and_separated_inputs_v1.json)、[下一执行器CPU准备范围](next_CPU_first_triplet_executor_preparation_scope_v1.json)、[成功资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E523跨片段输入与门槛CPU准备完成**：8条原case_features路由通过，首例生成输入/评分GT分文件且逐字节核验；'
        '真实B1/CFM复算173个cap精确一致，E521全5985值及173/42/1440/7OR回放通过。两条Scott局部预测限制不迁移，原科学173cap不变；'
        '两次CPU导入/评分域停止保留，修正接线后完成，三次资源均闭。下一只CPU接三方法前向/参考交接与2100秒共享停止预检，GPU未准入。'
        '0GPU/模型/新点/训练，真实173/173保持。见[输入与案例合同准备]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E523跨片段输入与门槛CPU准备完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-523 |' not in raw and raw.count(b'| E-522 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-523 | 首例跨片段输入/案例合同CPU实现 | 8路原特征适配，生成/GT分离，真实B1/CFM/E521回放 | 173cap/5985值精确，原173/42/1440/7OR通过；两次停止保留、三CPU资源闭 | '
        '[输入与门槛](../'+p.NS+'/result_summary_zh.md) | 新片参考未生成、GPU未准入，物理浮点边界等价未认证 | 下一只CPU接三方法实际执行器/交接/共享停止，无新实测 |')
    path.write_bytes(raw.replace(b'| E-522 |',(row+nl).encode('utf8')+b'| E-522 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS);p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    files=[]
    for ns in namespaces:files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files+=['assets/'+n for n in ('cross_clip_contract_e523_v1.py','prepare_e523_cross_clip_contract_v1.py',
        'prepare_e523_cross_clip_contract_r2.py','prepare_e523_cross_clip_contract_r3.py','build_e523_physical_loader_repair_v1.py',
        'build_e523_scoring_slice_repair_v1.py','audit_e523_cross_clip_contract_v1.py','finalize_e523_delivery_v1.py')]+DOCS
    p.c.require(not any(path.endswith('/post_delivery_check_v1.json') for path in files),'Fresh immutable E523 receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E523_INPUT_ADAPTER_AND_CASE_LOCAL_CONTRACT_CPU_PREPARATION_DELIVERED',
        bindings=[p.c.snapshot(path)['binding'] for path in files],original_process_exit_facts=exits,failed_CPU_attempts_preserved=2,
        all173_caps_replayed_exact=True,all5985_E521_values_replayed_exact=True,separated_generation_has_no_GT=True,
        actual_quality='173/173_SINGLE_TUNED_CASE_UNCHANGED',first_cross_clip_case_executed=False,GPU_execution_ready=False,
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,new_GPU_calls=0,new_model_calls=0,
        new_parameter_points=0,new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0,
        next_work='CPU only first three-method forward executor, matched references, contract handoff and shared deadline/STOP preflight',
        workbench_update=update,workbench_check=check,diff_check=diff))
    print(json.dumps(dict(status='PASS_E523_DELIVERY',files=len(files),original_process_exit_facts=exits,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
