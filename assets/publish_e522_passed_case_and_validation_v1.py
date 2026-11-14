# -*- coding: utf-8 -*-
"""Record exact passing-case margins, exposed data boundaries and next CPU scope."""
from pathlib import Path
from fractions import Fraction as F
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e522_passed_case_and_validation_v1 as p


def main():
    result=p.read(p.NS+'/CPU_result_v1.json');audit=p.read(p.NS+'/independent_exact_guards_and_stdlib_val_readback_v1.json')
    design=p.read(result['validation_design_binding']['path']);sides=p.read(result['physical_binding']['path'])
    out=p.read(p.NS+'/CPU_owned_outcome_v1.json');metrics=p.read(result['metric_binding']['path'])
    p.c.require(audit['exact_positive_original_sides']==11970 and audit['val_prior_exposure_disclosed']
        and audit['E515_retained']==169 and audit['E515_numeric_worsenings']==121
        and not audit['GPU_execution_ready'] and not out['errors'] and out['resources_closed'],
        'Actual pass and honest exposed-val readiness independently reviewed')
    plan=p.read(p.NS+'/CPU_plan_v1.json');bind=lambda path:p.c.snapshot(path)['binding']
    inputs={b['path']:b for b in plan['input_bindings']}
    for path in [p.NS+'/'+n for n in ('CPU_plan_v1.json','CPU_result_v1.json','CPU_owned_outcome_v1.json',
        'all173_exact_gains_regressions_and_headroom_v1.json','all_original_side_readback_and_four_resolved_targets_v1.json',
        'cross_clip_development_validation_design_v1.json','independent_exact_guards_and_stdlib_val_readback_v1.json')]:inputs[path]=bind(path)
    for path in ('assets/run_v5_rollout_stage0.py','assets/current28_native_gate_e375_v1.py','assets/fixed_point_gate_e342_v1.py',
        'assets/experimental_rollout_pair_quality_v1.py','assets/face_min_branch_e338_v1.py','utils/rollout_objectives.py',
        'assets/probe_e296_finite_points_v1.py','assets/execute_e521_fixed_reserve_candidate_v1.py',
        'assets/fixed_E470_affine_correction_e513_v1.py'):inputs[path]=bind(path)
    scope=dict(status='CPU_ONLY_FIRST_CROSS_CLIP_CASE_ADAPTER_AND_LOCAL_GUARD_PREPARATION',
        input_bindings=list(inputs.values()),validation_design_binding=result['validation_design_binding'],
        first_case=design['future_first_case_only'],CFM_delta_metadata_binding=plan['CFM_delta_metadata_binding'],
        scope='CPU-only prepare the fixed first exposed-val triplet. Implement and verify a no-GT-generation adapter from the existing16-field bank to original case_features and scoring GT; preserve zero-based speaker, statistics, four windows, own generated history and seeds. Define a new-case173 metric/profile and physical/min/OR contract compiler from matched new B1 and original fixed CFM reference values, never old Scott caps. Exercise real saved E296 B1/CFM and E521 outputs against the same original evaluator/173 zero-tolerance cap rule without inference or refit. Review the future reference/CFM/E521 construction and independent owned phase lifecycle and current resource gates; quantify one-triplet cost/stop budget before any GPU consumption. This preparation does not run GPU, construct new parameter/output points, solve new coefficients, train, promote or read sealed outputs. Do not automatically launch the remaining seven cases. Existing time authorization remains in force.',
        current_stage_GPU_authorized=False,future_first_triplet_only=True,remaining_cases_auto_authorized=False,
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_output_points=0,new_coefficients=0,new_solver_calls=0,optimizer_updates=0)
    p.save('next_CPU_first_cross_clip_case_preparation_scope_v1.json',scope)
    report=f'''# E522：通过单例的余量/退化复核与跨片段开发验证准备

当前实际结果保持 **173/173、42/42、1440/1440、7/7 OR**。本轮重新核对全部原侧：11970侧的已存实际精确余量均严格为正，没有零余量或失败侧。相对E515，原169项通过全部保住，4项失败解决；121项数值变差完整记录，不将“全部达界”写成“每项都改善”。

本轮仅CPU读取已有结果及开放val输入，未生成新模型输出、参数点、系数或梯度。

## 四项原失败的实际余量

各行保留自己的原物理单位，不能相加为统一质量分数。

| 原侧 | E515实际余量 | E521实际余量 | 旧经验储备 | 新不利预测误差 | 新误差超过旧储备 |
|---|---:|---:|---:|---:|---|
'''
    for row in sides['four_E515_failed_sides']:
        report+='| {} | {:.12g} | {:.12g} | {:.12g} | {:.12g} | {} |\n'.format(row['original_side_index'],
            float(F(row['E515_exact_slack'])),float(F(row['E521_exact_slack'])),float(F(row['fixed_empirical_reserve'])),
            float(F(row['exact_new_adverse_prediction_error'])),'是' if row['observed_new_adverse_error_exceeds_fixed_reserve'] else '否')
    report+='''
嘴部19号侧的新不利预测误差确实超过固定经验储备，但额外预测余量仍覆盖了超出的部分，所以实际余量保持正值。其余三项旧失败的新不利误差小于旧储备。**这直接说明：经验储备是来自旧点的启发式量，不是对新点误差的严格上界。** 不能因单例通过而改变这一性质。

完整原侧余量以原顺序精确分数摘要复核，12条最小E470行缩放余量另列。该缩放仅便于定位，不是感知质量、参数安全距离或跨案例稳健性保证。原界和科学容差均未放宽。

## 可复用的四条来源与边界

重新核验E259现成开放val条件包的完整SHA、16个字段、全部有限值、shape/dtype、60对目标重叠、60对原始音频重叠和四条184帧GT拼接；四组当前模型统计逐字节相同。来源清单记录train与val片段ID无交集，当前调参片段为train中的 `2_scott_0_26_26`，以下四片均与其不同。

| 来源 | 原val缓存前四窗 | 新验证提交域（15 FPS源帧，右端不含） |
|---|---|---|
'''
    for case in design['cases'][::2]:
        report+='| {} | {} | [100,160) |\n'.format(case['clip_id'],case['val_cache_window_indices'])
    report+='''
这些四片及两个种子过去已在E260/E261用于另一种分支采样器的开发评价。本轮没有读取那些历史分支生成结果，也没有消费sealed输出；但不能把这组输入称为未见测试集、未见说话人或从未观察。E9选模暴露和录音会话独立性也没有被完整审计。

因此下一步属于**跨片段开发验证**，用于检验固定E521参数在当前调参片段之外的表现；后续仍需独立测试才能支撑更强泛化结论。

## 冻结的验证设计

固定全部四片和144123、244123两个种子，共8个案例；不按新输出选择来源或种子。每案例用原RK4/50、4窗冷启动、60个唯一提交帧、4帧lookahead、各方法独立生成20帧历史，GT只供评分。重叠窗口和同片两种子不当成8个独立片段。

每案例三个固定参数方法：

1. 未移动E9参数与既有B1缓冲；
2. 原E296固定CFM位移参数点与同一B1缓冲；
3. 已实测E521固定参数点与同一B1缓冲。

不在新案例上重求CFM位移、修正系数或步长。全部原参数点定义保持。方法顺序按事先固定的轮换/反向表记录，用于减少统一顺序的混淆，不宣称已消除硬件顺序偏差。

完整设计24次前向，每网络预计19200次场求值。但**只先准备第一例** `1_wayne_0_89_89/144123/cold_start_first60`，顺序B1→原CFM→固定E521；其余7例不会自动启动，本轮也未启动第一例。

新案例必须重新生成配对B1和原CFM参考，不能拿旧Scott输出或旧分支采样器的原50输出代替。每项原生误差的门槛公式预先固定为两项新配对参考的最小值，容差0；物理侧、1440下限和OR也必须从各案例自身GT/参考推导并证明与原生门等价。**Scott单例的173个绝对数值门槛不能直接搬过去。**

## 目前完成与尚缺

输入包和来源/统计可用，固定候选参数摘要及系数已绑定，原CFM大图的原绑定与当前文件身份保持。本轮未重新读取1.248GB原CFM图计算全SHA，不能声称大图运行时准入已完成。

还需要：16字段输入到原case_features/评分接口的真实适配、新B1/CFM参考的独立前向流程、各案例原生/物理门槛编译器、首例三方法的资源/时间预算与状态恢复启动检查。当前 `GPU_execution_ready=false`，不会用当前Scott执行器直接换bank路径就运行。

下一CPU阶段只完成这些适配和预检，并用已有真实B1/CFM/E521数据回放原173项公式。无需重跑当前已通过点，不训练、不推广检查点、不改默认推理或论文正文。

## 执行与独立读回

'''
    report+=f'''CPU worker{result['CPU_seconds']:.3f}秒，守护{out['owner_seconds']:.3f}秒，峰值主存{out['peak_RSS_bytes']/(1<<20):.2f} MiB。独立程序另用标准库直接解析NPZ/NPY、整数与精确分数复核，不导入NumPy/Torch；全部原侧摘要一致，16字段/60目标重叠/60音频重叠一致。原CPU进程PID{audit['original_CPU_exit_fact']['pid']}、Job和物理句柄已确认关闭。

证据：[173项全部收益/退化](all173_exact_gains_regressions_and_headroom_v1.json)、[原侧与四个已解决目标](all_original_side_readback_and_four_resolved_targets_v1.json)、[固定跨片段设计](cross_clip_development_validation_design_v1.json)、[独立精确/输入复核](independent_exact_guards_and_stdlib_val_readback_v1.json)、[下一首例CPU准备范围](next_CPU_first_cross_clip_case_preparation_scope_v1.json)、[资源清理](CPU_owned_outcome_v1.json)。
'''
    with (ROOT/p.NS/'result_summary_zh.md').open('x',encoding='utf8',newline='\n') as f:f.write(report)
    notice=('> **2026-10-20 E522通过单例与跨片段输入CPU复核完成**：11970原侧实际余量均严格正，原169项全保留/4项解决/121项数值退化完整保留；'
        '嘴部新不利误差超过旧储备仍通过，证实储备不是严格误差界。四条已暴露val输入SHA/16字段/重叠/统计复核通过；'
        '固定四片×两种子三方法开发验证，非未见测试，Scott绝对门槛禁止迁移。下一只CPU准备首例新配对参考与各案例门槛；GPU尚未准入。'
        '资源闭，0GPU/新点/求解/训练，实际173/173保持。见[复核与跨片段方案]({link})。')
    for file in ('PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md'):
        path=ROOT/file;raw=path.read_bytes();assert 'E522通过单例与跨片段输入CPU复核完成' not in raw.decode('utf8')
        nl='\r\n' if b'\r\n' in raw else '\n';link=('../' if file.startswith('paper-workbench/') else '')+p.NS+'/result_summary_zh.md'
        addition=(notice.format(link=link)+nl+nl).encode('utf8')
        if file=='PROGRESS.md':raw=addition+raw
        else:
            i=raw.index(b'\n')+1;raw=raw[:i]+nl.encode()+addition+raw[i:]
        path.write_bytes(raw)
    path=ROOT/'paper-workbench/experiments.md';raw=path.read_bytes();assert b'| E-522 |' not in raw and raw.count(b'| E-521 |')==1
    nl='\r\n' if b'\r\n' in raw else '\n'
    row=('| E-522 | 通过单例与跨片段开发验证准备 | 全173退化/11970正余量，四val输入标准库独立读回 | 4项解决/169保留/121数值退化；16字段与重叠/统计通过，8例设计固定 | '
        '[复核与新案例方案](../'+p.NS+'/result_summary_zh.md) | val已暴露非独立测试，储备非误差界；新案例不可用Scott绝对阈值 | 资源闭，0GPU/新点；下一只CPU准备首例三方法及门槛 |')
    path.write_bytes(raw.replace(b'| E-521 |',(row+nl).encode('utf8')+b'| E-521 |',1))
    print('Published E522 passing-case review and unexecuted exposed-val first-case preparation')


if __name__=='__main__':main()
