# -*- coding: utf-8 -*-
"""Record the real local history intervention and its limited scientific conclusion."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys
ROOT=Path(__file__).absolute().parents[1];NS='logs/e253_cross_history_20261013';OUT=ROOT/NS
RECORD='paper-workbench/records/2026-10-13-local-cross-history.md'
def after_title(path,text):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n')+1;p.write_bytes(raw[:i]+b'\n'+text.encode('utf8')+b'\n'+raw[i:].lstrip(b'\r\n'))
def table(path,rows):
    p=ROOT/path;raw=p.read_bytes();i=raw.index(b'\n',raw.index(b'|---'))+1;p.write_bytes(raw[:i]+rows.encode('utf8')+raw[i:])
def document():
    a=json.loads((OUT/'actual_outcome_v1.json').read_bytes());q=json.loads((OUT/'cross_history_metrics_v1.json').read_bytes());review=json.loads((OUT/'actual_self_review_v1.json').read_bytes());p=json.loads((OUT/'protocol_v1.json').read_bytes())
    assert a['status']=='PASS_CROSS_HISTORY_GENERATION' and review['status']=='PASS_AUTHOR_REAL_CROSS_HISTORY_EVIDENCE_AUDIT'
    rows=q['selected_case']['cell_rows'];contrasts=q['selected_case']['contrast_rows'];mouth=next(x for x in contrasts if x['region']=='mouth_jaw');arm=next(x for x in contrasts if x['region']=='arm')
    cells={(x['solver_steps'],x['history_steps']):x for x in rows}
    brief=f"真实2×2历史交换通过：25步+50历史嘴/颌RMSE{cells[(25,50)]['mouth_RMSE']:.5f}，50步+25历史仍{cells[(50,25)]['mouth_RMSE']:.5f}；所选窗口退化主要跟随输入历史。600实际场调用、更新0，默认50/训练NO_GO。"
    matrix=''.join(f"| {s} | {h} | {cells[(s,h)]['mouth_RMSE']:.8f} | {cells[(s,h)]['arm_RMS_deg']:.8f} |\n" for s,h in ((50,50),(25,50),(50,25),(25,25)))
    effects=''.join(f"| {x['region']} / {x['metric']} | {x['diagonal_total']:+.10f} | {x['solver_25_minus_50_at_H50']:+.10f} | {x['history_H25_minus_H50_at_S50']:+.10f} | {x['interaction']:+.10f} |\n" for x in contrasts)
    allclips=''.join(f"| {x['clip']} | {x['region']} | {x['mean_solver_effect']:+.10f} | {x['mean_history_effect']:+.10f} | {x['interaction']:+.10f} |\n" for x in q['contrast_rows'])
    times=''.join(f"| {x['steps']} | {x['history_steps']} | {x['actual_field_calls']} | {x['sampling_seconds']:.7f} | {x['pid']} |\n" for x in a['results'])
    body=f'''# 真实2×2历史交换：峰值窗口的退化主要跟随输入历史

日期：2026-10-13；E-253；D-206；R-2026-10-13-095。

{brief}

## 冻结问题与真实执行

E252定位Solomon、seed144123的window7、第90–99提交帧为最大嘴/颌新增SSE块。本轮将求解步数与已保存历史分开干预：50/50和25/25先复现原E251整个窗口，随后执行25/50与50/25两个交叉格。历史指20帧完整141维姿态+51维表情前缀，来自各求解器原自身历史链，未使用GT前缀。

四个组合各用新GPU进程，原E9 checkpoint与配置、bank的同一window7、seed144130、float32[4,34,192]固定；四条原train片全部同时保留。实际CUDA RNG state SHA与原E251该窗一致。采样前20帧逐位保留输入历史；输出[20:30]对齐GT[90:100]做CPU后验评分，硬前缀与4帧lookahead不计入质量。没有预热场调用、平滑、裁剪或修改默认推理。

对角格50/50与25/25的全部4片×34帧×192维输出逐位等于原E251保存窗口；两个交叉格在对角格通过后才启动。作者用stdlib解析NPY并直接比较原字节，额外核对每格四片的20帧历史和整个对角输出。失败时执行器会停止，不放宽逐位重现要求。

## 所选Solomon窗口的2×2结果

| 求解步数 | 保存历史的来源步数 | 嘴/颌RMSE | 手臂姿态RMS° |
|---:|---:|---:|---:|
{matrix}
在固定50步历史下，改为25步没有增加本窗嘴/颌误差；在固定25步历史下，改为50步也没有将误差降回50/50水平。手臂同样主要跟随保存历史。因此可以作局部干预结论：所选窗口的退化主要由进入窗口时的历史差异驱动，本窗单独加回50步不足以恢复。尚未定位历史差异首次产生的窗口或机制。

## MSE分解与交互

以50步求解器+50步历史为基线，定义步数效应Y(25,H50)−Y(50,H50)、历史效应Y(50,H25)−Y(50,H50)，并保留交互Y(25,H25)−Y(25,H50)−Y(50,H25)+Y(50,H50)。三项之和等于原对角差，分解在MSE上进行，未把RMSE线性相加。

| 区域 / 指标 | 对角总差 | 固定H50步数效应 | 固定S50历史效应 | 交互 |
|---|---:|---:|---:|---:|
{effects}
嘴/颌在H50/H25下的条件步数效应分别{mouth['solver_25_minus_50_at_H50']:+.10f}/{mouth['solver_25_minus_50_at_H25']:+.10f}；历史效应在S50/S25下分别{mouth['history_H25_minus_H50_at_S50']:+.10f}/{mouth['history_H25_minus_H50_at_S25']:+.10f}。步数效应为小幅负值，历史效应为较大正值；不以百分比把二者包装成总体因果贡献。

全部16个clip×组合质量行、816表情通道行、752关节行、8个区域对照与16个输出差异行保留。下面的“平均效应”仅是两个条件效应的算术平均，未给独立样本显著性或置信区间。

| 片段 | 区域 | 平均步数效应 | 平均历史效应 | 交互 |
|---|---|---:|---:|---:|
{allclips}
其他片段不必与Solomon有相同方向；这里固定一个种子与看过结果后选择的单窗，不是整条链、未见样本或总体非劣验证。历史交换同时替换姿态和表情，当前不能将其归因于表情历史单独变化，也不能证明姿态与表情的耦合方向。

## 成本、资源与零更新

| 求解步数 | 历史来源步数 | 实际场调用 | 同步采样秒数 | worker PID |
|---:|---:|---:|---:|---:|
{times}
合计600次真实forward_pre_hook计数，整个实验{a['outer_elapsed_seconds']:.3f}秒；四个新进程的冷计时不是新的无偏效率基准，速度结论仍引用E251完整链。parent PID {a['parent_pid']}；树RSS峰值{a['peak_tree_rss_bytes']}字节，CUDA allocated峰值674907648字节。180秒owner、60秒worker、75秒watchdog、2秒cleanup及4GiB RSS/2GiB CUDA/8MiB输出+1MiB reserve约束保持。

沿用真实kill-on-close Windows Job与CREATE_SUSPENDED→归属Job→resume启动，原STOP.json停止机制、QPC期限、树RSS与实际场调用上限生效。四份原Popen的8阶段物理关闭记录以及最终Job空成员/checked close均通过。运行后CIM核对parent和四个worker PID全部不存在；GPU显存回到观察到的1398MiB背景占用，没有将背景占用称为本实验泄漏。

所有参数/buffer完整SHA前后均为原encoder SHA 47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5，requires_grad=false、grad=None、优化器更新0。没有启动训练或访问sealed输出。1675份历史原件raw SHA/id5保持。CPU质量评分{q['elapsed_seconds']:.3f}秒、峰值RSS{q['peak_rss_bytes']}字节，30秒/2GiB观测约束，无OS硬CPU限制声明。

## 对论文与后续方法的影响

这是长序列联合姿态/表情生成的具体失效机制证据：只看单窗积分步数会漏掉输入历史的影响。论文可据此解释为何完整自身历史评价比冷窗口评价更有信息，并提出历史稳定性消融。它没有证明FM整体优越性、修复了整条链，或正式25步非劣。

不把“给25步喂50步历史”当成免费加速方案：该历史本身来自50步生成。也不实施“在峰值窗口切回50步即可修复”的策略，因为本窗50/H25结果仍较差。下一项准备固定25步，分别交换姿态141维与表情51维历史的2×2局部诊断，先逐位重现两个联合历史角点，再解释混合格；仅提出设计，未运行。它可检验局部历史影响来自哪一模态及交互，再决定追溯上游哪一窗口。

默认RK4/50，quality=EVALUATED_OPEN_DEVELOPMENT_ONLY、formal_margin=NOT_SET；完整梯度科学完成0/2、训练NO_GO。所有复核是作者自检，independent_review=false；正式论文正文保持原字节和SHA。

原件：[冻结协议](../../{NS}/protocol_v1.json)、[真实四进程结果](../../{NS}/actual_outcome_v1.json)、[全部局部质量与效应](../../{NS}/cross_history_metrics_v1.json)、[作者原字节/资源复核](../../{NS}/actual_self_review_v1.json)。[上一轮骨架与原音频预览](../../logs/e252_solomon_drift_20261013/solomon_gt_50_25_v2.mp4)。
'''
    record=ROOT/RECORD;assert not record.exists();record.write_bytes(body.encode('utf8'))
    after_title('paper-workbench/tasks.md','> **2026-10-13 E253真实局部干预**：'+brief+'见[R095](records/2026-10-13-local-cross-history.md)。\n\n- [x] P1 完成600次零更新真实历史交换；两个对角整窗逐位复现、固定历史/固定步数效应与交互、四片全部保留、原Popen/Job关闭通过。')
    table('paper-workbench/experiments.md','| E-253 | 求解步数×保存历史真实2×2 | window7/seed144130/batch4；四新GPU进程/600真实调用；对角逐位复现 | Solomon 25/H50嘴RMSE0.13283，50/H25仍0.16329；局部差异主要跟随历史；零更新/关闭通过 | [R095](records/2026-10-13-local-cross-history.md)、[metrics](../'+NS+'/cross_history_metrics_v1.json) | 单窗事后探索干预；不能区分姿态/表情历史或推广整链 | 完整局部干预；默认50/训练NO_GO；下一项模态历史拆分仅拟议 |\n')
    table('paper-workbench/records/README.md','| R-2026-10-13-095 | 2026-10-13 | [真实局部2×2历史交换](2026-10-13-local-cross-history.md) | E-253；D-206 | 原对角逐位重现，退化主要跟随历史；600真实调用/更新0，作者自检 |\n')
    after_title('paper-workbench/decisions.md','## 2026-10-13 D-206：局部退化跟随历史，先拆分模态历史而不实施临时加步数策略\n\n'+brief+' 不将50步历史当成免费的25步加速；本窗切回50步也未恢复。下一项固定25步，分开交换姿态/表情历史以检查模态作用与交互，仅提出，不运行。保留全四片与局部探索边界，正式非劣未准入、完整梯度0/2。见[R095](records/2026-10-13-local-cross-history.md)。\n')
    for path in ('PROGRESS.md','PAPER_WORKBENCH.md'):after_title(path,'> **2026-10-13 E253真实局部干预**：'+brief+'见[当前记录]('+RECORD+')。')
    spec=importlib.util.spec_from_file_location('e253_runner',ROOT/'assets/probe_e253_cross_history_v1.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    design=dict(status='PROPOSED_NOT_EXECUTABLE_MODALITY_HISTORY_2X2',window_index=7,seed=144130,solver_steps=25,batch_size=4,shape=[4,34,192],pose_history_channels=[0,141],face_history_channels=[141,192],history_frames=[0,20],pose_history_sources=[50,25],face_history_sources=[50,25],expected_field_calls=400,corner_bitwise_required=True,corner_reference=dict(all50=NS+'/generated_25_50.npy',all25=NS+'/generated_25_25.npy'),GT_prefix=False,authority_issued=False,execution_ready=False,optimizer_updates=0,training_admission='NO_GO')
    runtime.save('next_modality_history_design_v1.json',design)
    print(json.dumps(dict(status='DOCUMENTED_E253_LOCAL_HISTORY_INTERVENTION',brief=brief),ensure_ascii=False))
def workbench():
    target=ROOT/'logs/e253_workbench_cli_raw_20261013.json';assert not target.exists();rows=[]
    for args in (['update'],['status'],['check','--strict']):
        command=[sys.executable,'-I','-S','-B','-X','utf8','paper-workbench/tools/workbench.py']+args
        result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30);row=dict(attempts=1,command=command,exit_code=result.returncode)
        for kind,raw in (('stdout',result.stdout),('stderr',result.stderr)):
            row.update({kind+'_base64':base64.b64encode(raw).decode('ascii'),kind+'_bytes':len(raw),kind+'_sha256':hashlib.sha256(raw).hexdigest(),kind+'_text':raw.decode('utf8','replace')})
        rows.append(row)
    with target.open('xb') as f:f.write((json.dumps(rows,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(exit_codes=[r['exit_code'] for r in rows],status_output=rows[1]['stdout_text'],check_output=rows[2]['stdout_text']),ensure_ascii=False))
if __name__=='__main__':
    if sys.argv[1:]==['--document']:document()
    elif sys.argv[1:]==['--workbench']:workbench()
    else:raise ValueError('Explicit documentation or workbench mode required')
