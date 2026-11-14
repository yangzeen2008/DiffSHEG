# -*- coding: utf-8 -*-
"""Document the real modal-history intervention and a bounded next design."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e254_modality_history_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-modal-history-direction.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());q=json.loads((OUT/'modality_history_metrics_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes());review=json.loads((OUT/'actual_self_review_v1.json').read_bytes())
    assert a['status']=='PASS_MODALITY_HISTORY_GENERATION' and q['face_invariance_all_passed'] and review['face_source_consistency_passed']
    rows=q['selected_case']['cell_rows'];effects=q['selected_case']['contrast_rows'];gaps=q['selected_case']['output_gap_rows'];cells={(x['pose_history_steps'],x['face_history_steps']):x for x in rows}
    brief='真实模态历史交换通过：所选窗口嘴/颌退化跟随表情历史，姿态历史对后续表情输出为逐位零影响；表情历史可影响姿态。400真实场调用、更新0，默认50/训练NO_GO。'
    matrix=''.join(f"| {ph} | {fh} | {cells[(ph,fh)]['mouth_RMSE']:.8f} | {cells[(ph,fh)]['arm_RMS_deg']:.8f} |\n" for ph,fh in ((50,50),(25,50),(50,25),(25,25)))
    contrasts=''.join(f"| {x['region']} / {x['metric']} | {x['total']:+.10f} | {x['pose_H25_minus_H50_at_F50']:+.10f} | {x['face_H25_minus_H50_at_P50']:+.10f} | {x['interaction']:+.10f} |\n" for x in effects)
    allclips=''.join(f"| {x['clip']} | {x['region']} | {x['mean_pose_history_effect']:+.10f} | {x['mean_face_history_effect']:+.10f} | {x['interaction']:+.10f} |\n" for x in q['contrast_rows'])
    timing=''.join(f"| {x['pose_history_steps']} | {x['face_history_steps']} | {x['sampling_seconds']:.7f} | {x['actual_field_calls']} | {x['pid']} |\n" for x in a['results'])
    face_gaps=[x['arm_output_gap_rms_deg'] for x in gaps if x['comparison'].startswith('face_')];pose_gaps=[x['arm_output_gap_rms_deg'] for x in gaps if x['comparison'].startswith('pose_')]
    peak_cuda=max(x['whole_worker_cuda_peaks']['cuda_allocated_bytes'] for x in a['results'])
    body=f'''# 模态历史交换：表情历史独立延续，并影响姿态分支

日期：2026-10-13；E-254；D-207；R-2026-10-13-096。

{brief}

## 为什么做这项

E253已通过实际2×2干预，说明Solomon峰值窗口的退化主要跟随输入历史。本轮进一步拆开141维姿态和51维表情历史，确定局部影响属于哪种模态，并与论文已有的表情→姿态条件路径核对。使用真实模型与GPU采样，没有模拟回调或替代模型。

固定E9 checkpoint、RK4/25、window7、seed144130、batch4 float32[4,34,192]；分别从原E251的50/25步生成链提取同一20帧前缀。组合为P50/F50、P25/F25、P50/F25、P25/F50；四个新进程依次执行，前两个完整历史角点必须逐位重现E253对应窗口，才允许混合格启动。四个组合的实际CUDA RNG state SHA与原E251一致，GT不用于生成。

输入前缀[0:20]保持全部硬掩码，按姿态[0:141]/表情[141:192]逐列替换。质量只评价提交的自由帧[20:30]，对应原片GT[90:100]。4帧lookahead未计入质量；另作表情分支一致性检查时使用全部未知帧[20:34]，明确包含lookahead。

## Solomon所选窗口结果

| 姿态历史来源步数 | 表情历史来源步数 | 嘴/颌RMSE | 手臂姿态RMS° |
|---:|---:|---:|---:|
{matrix}
固定表情历史时，替换姿态历史不会改变嘴/颌误差，且不是四舍五入造成的相等：四片×两种表情历史的8个检查中，全部14个未知帧的51维原始表情输出字节完全相同，最大差为0。

更换表情历史则使Solomon嘴/颌输出间RMSE达到0.04100882，质量误差从0.13282705变为0.16285032。其嘴/颌局部退化完全跟随表情历史，姿态历史效应和交互均为0。

手臂对两类历史均有响应：固定姿态历史更换表情历史，输出姿态间RMS变化分别{face_gaps[0]:.8f}/{face_gaps[1]:.8f}°；固定表情历史更换姿态历史，分别{pose_gaps[0]:.8f}/{pose_gaps[1]:.8f}°。输出差异幅度与相对GT的误差变化是不同量，未混用。

## 保留交互的MSE分解

以P50/F50为基线，姿态历史效应为Y(P25,F50)−Y(P50,F50)，表情历史效应为Y(P50,F25)−Y(P50,F50)，交互为Y(P25,F25)−Y(P25,F50)−Y(P50,F25)+Y(P50,F50)。三项之和等于两完整历史角点的总差，不把RMSE线性相加。

| 区域 / 指标 | 完整历史总差 | 固定F50姿态效应 | 固定P50表情效应 | 交互 |
|---|---:|---:|---:|---:|
{contrasts}
Solomon手臂误差的主要局部变化跟随姿态历史，表情历史也造成较小变化。其他片段的表情历史对手臂质量影响有正有负；“单向条件路径存在”不能等同于“表情变化一定让姿态质量变差”。

| 片段 | 区域 | 平均姿态历史效应 | 平均表情历史效应 | 交互 |
|---|---|---:|---:|---:|
{allclips}
全部16个clip×组合质量行、816表情通道行、752关节行、8区域对照、16输出差异及8逐位一致性检查保留。均为固定一个种子、看过结果后选定的一个窗口；重叠帧、关节和通道不视为独立样本，未给总体置信区间或非劣结论。

## 与实际源码和论文主题的关系

原[UniDiffuser源码](../../models/transformer.py)的_forward_impl第{p['source_readout']['line_start']}–{p['source_readout']['line_end']}行，将gesture/expression及其前缀分开；encoder_exp接收expression，预测表情经expr_cond输入姿态分支。当前实测与这一方向相符：姿态历史不反向改变表情，表情历史会改变姿态。

这是论文“联合姿态与表情生成”中的具体运行态机制证据：表情历史既关系表情连续生成，也可通过已有条件路径影响姿态。因此效率候选不能只看当前窗口成本或手势误差，需要同时检查两模态自身历史与下游响应。本轮没有新增架构；不把对既有路径的验证当作新颖性证明，也不将单窗局部干预推广成整链根因或总体效果。

混合历史是人为的局部干预，可能改变原联合历史的相关性，不能直接当作上线推理方案。源于50步的历史本身有计算成本；不能用其作为免费的25步稳定输入。当前也未证明哪一个上游窗口首次产生了表情偏移。

## 真实成本、停止与复核

| 姿态历史 | 表情历史 | 同步采样秒数 | 实际场调用 | worker PID |
|---:|---:|---:|---:|---:|
{timing}
总400次实际模型forward_pre_hook调用，整体{a['outer_elapsed_seconds']:.3f}秒；parent PID {a['parent_pid']}，树RSS峰值{a['peak_tree_rss_bytes']}字节，CUDA allocated峰值{peak_cuda}字节。保持180秒owner/60秒worker/75秒watchdog/2秒cleanup、4GiB树RSS/2GiB CUDA/8MiB raw+1MiB reserve。没有额外预热，不从本轮冷窗口重新推断完整链加速比。

沿用原kill-on-close Windows Job、暂停出生后归属再resume、STOP.json、QPC期限、真实场调用上限和RSS检查。四Popen原物理8阶段关闭记录与最终空Job/checked close均通过。参数/buffer完整SHA前后保持原encoder 47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5；requires_grad=false、grad=None、更新0。没有训练、GT前缀、sealed输出或修改默认推理。

作者以stdlib直接解析NPY，逐帧逐模态比较所有硬前缀原字节，并比较完整角点与E253原窗口；全部通过。表情单向响应亦从原字节另行核对。CPU评分{q['elapsed_seconds']:.3f}秒、峰值RSS{q['peak_rss_bytes']}字节；30秒/2GiB为观测约束，未宣称CPU OS硬限制。1717份旧原件raw SHA/id5保持。作者自检，independent_review=false。

## 下一项

准备一次CPU源码可行性审查：能否在保持表情高精度的同时，减少姿态分支计算。先冻结分支时间点、实际encoder_exp/encoder_ges计数、随机流与历史口径，并要求全50步退化情形逐位回放现有联合采样器。通过后才设计小预算真实成本与完整自身历史对照；尚无已实现的分支采样器，也未运行该候选。当前干预仅提供设计依据，不能证明该分配可行或有质量收益。

默认RK4/50，quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET，完整梯度科学完成0/2、训练NO_GO；正式论文正文保持原字节和SHA。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[实际GPU结果](../../{NS}/actual_outcome_v1.json)、[全部模态质量与响应](../../{NS}/modality_history_metrics_v1.json)、[原字节/资源作者复核](../../{NS}/actual_self_review_v1.json)。
'''
    target=ROOT/RECORD;assert not target.exists();target.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E254真实模态干预**：'+brief+'见[R096](records/2026-10-13-modal-history-direction.md)。\n\n- [x] P1 完成姿态×表情历史真实2×2、完整角点逐位回放、8个表情输出不变检查及四片模态响应；400真实调用/更新0，原资源关闭通过。')
    table('paper-workbench/experiments.md','| E-254 | 姿态历史×表情历史真实2×2 | 固定RK4/25/window7/seed144130/batch4；四GPU进程/400真实调用 | 8个表情未知输出逐位不受姿态历史影响；Solomon嘴退化跟随表情，手臂主要跟随姿态且受表情影响；关闭通过 | [R096](records/2026-10-13-modal-history-direction.md)、[metrics](../'+NS+'/modality_history_metrics_v1.json) | 单窗人工混合干预，验证既有条件方向；非新架构/非整链修复 | 局部模态证据完整；分支预算CPU设计审查仅拟议；默认50/训练NO_GO |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-096 | 2026-10-13 | [真实模态历史交换与条件方向](2026-10-13-modal-history-direction.md) | E-254；D-207 | 表情历史独立延续并影响姿态；400真实调用、更新0，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-207：围绕表情历史与单向条件路径审查分支计算预算\n\n'+brief+' 混合历史仅作局部干预，不当部署方案；不将50步历史视为免费材料。下一项CPU审查保持表情精度、降低姿态计算的可行性，先核对分支时间点/计数和全50步回放；没有已实现候选，不宣称修复、加速或新颖性。见[R096](records/2026-10-13-modal-history-direction.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E254真实模态干预**：'+brief+'见[当前记录]('+RECORD+')。')
    spec=importlib.util.spec_from_file_location('e254_runner',ROOT/'assets/probe_e254_modality_history_v1.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    design=dict(status='PROPOSED_CPU_DIRECTIONAL_BRANCH_BUDGET_FEASIBILITY_AUDIT',motivation='local face-history propagation through existing directed expression-to-gesture conditioning',scope='CPU source/timing-contract design first; no GPU execution or training',
        candidate_hypothesis='preserve expression integration precision while reducing gesture branch evaluations',candidate_implemented=False,
        required_checks=['joint and split integrator time/state consistency, including RK4 intermediate states','exact all50 degenerate replay against original joint sampler','same source model/checkpoint/noise/own history, no GT history','actual expression/gesture/audio branch counters and full-chain wall timing','complete own-history pose and expression quality, per-clip exceptions retained'],
        directed_source_binding=next(x['binding'] for x in p['sources'] if x['binding']['path']=='models/transformer.py'),gpu_authority_issued=False,execution_ready=False,quality_benefit_proven=False,novelty_proven=False,optimizer_updates=0,training_admission='NO_GO')
    runtime.save('next_branch_budget_design_v1.json',design)
    print(json.dumps(dict(status='DOCUMENTED_E254_MODAL_RESPONSE',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e254_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):
            row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[x['exit_code'] for x in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    else:raise ValueError('Explicit documentation or workbench mode required')
