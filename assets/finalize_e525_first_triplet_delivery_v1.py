# -*- coding: utf-8 -*-
"""Deliver one actual first cross-clip triplet, including any bounded stop."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import triplet_runtime_e524_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.read(p.NS+'/execution_plan_v1.json');out=p.read(p.NS+'/actual_outcome_v1.json')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.c.verify(row)
    for b in plan['worker_bindings']:p.binding_check(b)
    token=p.read(p.NS+'/run_consumed_v1.json');p.binding_check(token['execution_plan_binding']);p.binding_check(token['resource_inventory_binding'])
    inventory=p.read(token['resource_inventory_binding']['path']);exits=[];phases=[]
    for phase in p.ORDER:
        path=ROOT/p.NS/(phase+'_owned_phase_outcome_v1.json')
        if not path.exists():continue
        row=p.read(path.relative_to(ROOT).as_posix());p.c.require(row['resources_closed'] and p.closed(row['owned_cleanup']),'Every attempted actual phase native resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        phases.append(dict(phase=phase,seconds=row['phase_seconds'],peak_RSS_bytes=row['peak_RSS_bytes'],errors=row['errors']))
    complete=out['status']=='COMPLETE_FIRST_CROSS_CLIP_TRIPLET' and not out['errors']
    audit=detail=contract=None;rows=[];summary=None
    bind=lambda path:p.c.snapshot(path)['binding']
    if complete:
        p.c.require(out['completed_phases']==p.ORDER and out['owner_seconds']<2100 and out['independent_binding'] is not None,
                    'All five phases and independent review completed within original owner')
        p.binding_check(out['independent_binding']);audit=p.read(out['independent_binding']['path'])
        hand=p.require_reference_handoff(plan);contract=p.read(hand['contract_binding']['path'])
        review=p.read(p.NS+'/FINAL_CPU/CPU_review_v1.json');p.binding_check(review['details_binding']);detail=p.read(review['details_binding']['path'])
        reference=contract['strict_paired_reference_profiles'];caps={r['metric']:r['original_native_cap'] for r in contract['native173_original_direct_guards']}
        for metric in sorted(caps):
            a=reference['unmoved_B1'][metric];b=reference['original_CFM_fixed_point'][metric];v=detail['native_profile'][metric]
            rows.append(dict(metric=metric,new_B1_value=a,new_CFM_value=b,fixed_E521_value=v,strict_new_case_cap=caps[metric],
                passed=v<=caps[metric],B1_change=v-a,CFM_change=v-b,worsened_vs_B1=v>a,worsened_vs_CFM=v>b))
        p.c.require(len(rows)==173 and audit['passed_native173']==sum(r['passed'] for r in rows)
            and audit['actual_point_passed']==out['actual_point_passed']==detail['all_guards_passed'], 'Every new-case paired native decision independently agreed')
        summary=dict(status='COMPLETE_NEW_WAYNE_FIRST_TRIPLET_NO_PROMOTION',case_id=plan['case']['case_id'],all173_rows=rows,
            passed_native173=audit['passed_native173'],passed_canonical42=audit['passed_canonical42'],passed_floor1440=audit['passed_floor1440'],
            physical_failed_sides=audit['physical_failed_sides'],OR_groups=audit['OR_groups'],actual_point_passed=audit['actual_point_passed'],
            native_worsenings_vs_B1=sum(r['worsened_vs_B1'] for r in rows),native_worsenings_vs_CFM=sum(r['worsened_vs_CFM'] for r in rows),
            methods_parameter_state_hashes=plan['expected_point_state_hashes'],new_unique_parameter_definitions=0,temporary_state_reconstructions=3,
            original_173_tuned_case_unchanged=True,historical_val_exposure_disclosed=True,untouched_test_or_generalization_claim=False,
            optimizer_updates=0,checkpoint_promoted=False,default_changed=False)
        p.save('all173_new_reference_gains_and_regressions_v1.json',summary)
    scope_inputs=[bind(p.NS+'/actual_outcome_v1.json'),bind(p.NS+'/execution_plan_v1.json')]
    for phase in p.GPU_POINTS:
        path=ROOT/p.NS/phase/'GPU_worker_result_v1.json'
        if path.exists():
            receipt=p.read(path.relative_to(ROOT).as_posix());scope_inputs += [bind(path.relative_to(ROOT).as_posix()),receipt['raw_binding'],receipt['construction_binding']]
    if complete:scope_inputs += [out['independent_binding'],bind(p.NS+'/all173_new_reference_gains_and_regressions_v1.json'),hand['contract_binding'],review['details_binding']]
    next_scope=dict(status='CPU_ONLY_SAVED_FIRST_CROSS_CLIP_RESULT_REVIEW_NO_MORE_CASES',input_bindings=scope_inputs,
        scope=('CPU-only review this saved first Wayne cross-clip result and all173 paired changes, physical failures, floors and OR witnesses. Compare against tuned Scott result without pooling cases or retuning parameters. Identify whether the fixed candidate transfers and what limitations remain. No coefficient refit, new point/output, GPU/AD, training, promotion, sealed outputs, retry or remaining seven cases.' if complete else
        'CPU-only inspect this stopped first-triplet attempt, exact stderr/phase receipts and source wiring. Preserve any captured actual reference and original stop. No automatic GPU retry, new point, coefficient change, training or remaining cases. Any repaired future entry must have a new namespace and independent readiness under the existing user time preference.'),
        actual_execution_complete=complete,actual_point_passed=out['actual_point_passed'] if complete else None,
        new_GPU_calls=0,new_parameter_points=0,new_output_points=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0)
    p.save('next_CPU_saved_first_cross_clip_review_scope_v1.json',next_scope)
    if complete:
        passed=audit['actual_point_passed'];OR=sum(x['passed'] for x in audit['OR_groups'])
        meaning=('本次Wayne开发案例通过全部新配对原条件。' if passed else '本次Wayne开发案例未通过全部新配对原条件，旧Scott单例通过没有直接转化为本案例完整通过。')
        report=f'''# E525：首个跨片段Wayne三方法真实验证完成

**{meaning}** 运行完整与科学通过分开记录。旧Scott调参案例173/173保持；本次没有根据新结果改系数或再测试其他案例。

| 新案例验收 | 固定E521候选 |
|---|---:|
| 原生指标 | {audit['passed_native173']}/173 |
| 原区域 | {audit['passed_canonical42']}/42 |
| 原下限 | {audit['passed_floor1440']}/1440 |
| 物理失败侧 | {len(audit['physical_failed_sides'])} |
| OR组 | {OR}/7 |

案例固定为 `1_wayne_0_89_89/144123/cold_start_first60`，原val缓存123–126窗，GT评分为15 FPS源帧[100,160)，4个冷启动窗口/60个唯一提交帧。该val片段有历史开发暴露，不能称为未见测试、未见说话人或泛化证明。

## 三个真实参数点与新参考

B1、原固定CFM和固定E521分别完成新条件下的一次真实前向，四网络各800次场求值，三方法每网络合计2400次。每方法先核验原数据无关完整参数/缓冲摘要，再输入同一新Wayne条件；没有优化器、梯度或系数求解。

GPU只读取已分离的生成字段，不读取评分GT或旧Scott输出。各自使用空初始历史、自己的生成20帧前缀及配对随机流。三个13数组、掩码、生成递推和60帧拼接独立复核。

B1/CFM新参考的原进程和资源关闭后，CPU才从它们计算新案例每项原生误差的双参考最小cap，科学容差0。新参考→新合同→固定候选交接的输入、评分、案例ID和系数SHA均绑定；没有将旧Scott绝对cap用于新案例。

## 全部收益与退化

候选相对新B1有{summary['native_worsenings_vs_B1']}项数值变差，相对新CFM有{summary['native_worsenings_vs_CFM']}项数值变差。全部173项原始值、两组变化、是否越界均保存，不只展示改善指标。

| 未通过原生指标 | 新B1 | 新CFM | 固定E521 | 新双参考cap |
|---|---:|---:|---:|---:|
'''
        for row in rows:
            if not row['passed']:report+='| {} | {:.10g} | {:.10g} | {:.10g} | {:.10g} |\n'.format(row['metric'],row['new_B1_value'],row['new_CFM_value'],row['fixed_E521_value'],row['strict_new_case_cap'])
        if audit['passed_native173']==173:report+='| 无 | — | — | — | — |\n'
        report+='\n| 物理失败侧 | 原条件 | 越界量 |\n|---|---|---:|\n'
        for row in audit['physical_failed_sides']:report+='| {} | {} | {:.10g} |\n'.format(row['original_side_index'],row['key'],row['excess'])
        if not audit['physical_failed_sides']:report+='| 无 | — | — |\n'
        report+='''
直接原生门和物理侧/OR均检查，未把平方表达的浮点边界当成已证明的全局等价。新案例不继承旧Scott两项局部预测限制；原173科学cap公式固定，GT和新参考取值按本案例产生。

## 资源、边界与下一步

'''
        report+=f'''原共享2100秒owner实际用时{out['owner_seconds']:.3f}秒，包含三个GPU阶段、参考合同CPU、最终CPU及独立读回。启动显存{inventory['GPU_free_MiB']} MiB，可用主存{inventory['host_available_bytes']/(1<<30):.3f} GiB。所有五个阶段原进程、Job和物理句柄均关闭，原模型源状态/对象/版本/RNG恢复通过。

下一步只用已有Wayne结果做CPU分析，不根据本例结果改候选或自动启动另外7例。两个种子、多个窗口或同片帧都不当作独立样本；单个开发案例不构成训练准入、默认切换或检查点推广。

'''
        brief=f'新Wayne实际{audit["passed_native173"]}/173、{audit["passed_canonical42"]}/42、{audit["passed_floor1440"]}/1440、{OR}/7 OR，物理失败{len(audit["physical_failed_sides"])}侧；科学通过={passed}'
    else:
        brief='首例有界停止，科学结果未准入，未自动重试'
        report=f'''# E525：首个跨片段三方法尝试有界停止

本次实际尝试未完成，科学结果未准入。旧Scott案例173/173保持；不会把局部捕获或已完成参考当成新Wayne候选结果。

完成阶段：`{out['completed_phases']}`。owner观测{out['owner_seconds']:.3f}秒；错误原件：

```json
{json.dumps(out['errors'],ensure_ascii=False,indent=2)}
```

已尝试阶段的原进程、Job和物理句柄均已核验关闭。所有stderr、参数构造和可能的真实输出保持原样，没有自动GPU重试、调系数、训练或启动其他案例。下一步仅CPU检查具体停止原因及修正版准备；没有读取sealed输出或修改原论文/默认推理。

'''
    report+='| 阶段 | 秒 | 峰值主存MiB | 错误数 |\n|---|---:|---:|---:|\n'
    for phase in phases:report+='| {} | {:.3f} | {:.2f} | {} |\n'.format(phase['phase'],phase['seconds'],phase['peak_RSS_bytes']/(1<<20),len(phase['errors']))
    report+='\n证据：[实际结果](actual_outcome_v1.json)、[固定执行计划](execution_plan_v1.json)、[下一CPU范围](next_CPU_saved_first_cross_clip_review_scope_v1.json)。\n'
    if complete:report+='\n[全部173项新参考收益与退化](all173_new_reference_gains_and_regressions_v1.json)、[独立完整读回](independent_first_triplet_readback_v1.json)、[原生/物理验收](FINAL_CPU/new_case_native_and_physical_review_v1.json)、[新参考交接](REF_CPU/reference_handoff_v1.json)。\n'
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E525首例Wayne三方法实测已归档**：'+brief+'；原Scott173/173保持。'
        '新参考/参数身份/原资源与科学结果分开记录，未调系数或自动其他案例/训练。下一仅CPU检查已有结果。见[首例三方法实际记录]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E525首例Wayne三方法实测已归档' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-525 |' not in raw and raw.count(b'| E-524 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-525 | 首例Wayne/144123三方法实际尝试 | 新B1/原CFM→案例合同→固定E521，共享2100秒 | '+brief+' | [实际结果](../'+p.NS+'/result_summary_zh.md) | 开放开发暴露，原Scott173保持，非泛化/训练准入 | 所属资源闭；下一仅CPU已有结果检查，无其他案例 |')
    path.write_bytes(raw.replace(b'| E-524 |',(row+nl).encode('utf8')+b'| E-524 |',1))
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.c.require(r.returncode==0,'Delivery passed: '+args[-1]);return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS);p.c.require('broken links     : 0' in update['stdout'],'No broken links')
    nvidia=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[x.relative_to(ROOT).as_posix() for x in sorted((ROOT/p.NS).rglob('*')) if x.is_file()]
    files+=['assets/finalize_e525_first_triplet_delivery_v1.py']+DOCS
    p.c.require(not any(path.endswith('/post_delivery_check_v1.json') for path in files),'Fresh once-only first-triplet delivery receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E525_ACTUAL_ATTEMPT_AND_RESOURCES_DELIVERED',bindings=[bind(path) for path in files],
        actual_execution_complete=complete,actual_point_passed=audit['actual_point_passed'] if complete else None,
        new_case_passed_native173=audit['passed_native173'] if complete else None,old_Scott_actual_quality='173/173_UNCHANGED',
        original_process_exit_facts=exits,all_attempted_phases_resources_closed=True,original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        methods_executed=out['methods_executed'],automatic_retries=0,new_unique_parameter_definitions=0,new_solver_calls=0,new_coefficients=0,optimizer_updates=0,
        remaining_seven_cases_started=False,checkpoint_promoted=False,default_changed=False,sealed_outputs_read=False,
        next_work='CPU-only saved first-case result/stop review',workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=nvidia))
    print(json.dumps(dict(status='PASS_E525_DELIVERY',execution_complete=complete,passed_native173=audit['passed_native173'] if complete else None,
        actual_point_passed=audit['actual_point_passed'] if complete else None,files=len(files),original_process_exit_facts=exits,broken_links=0)))


if __name__=='__main__':main()
