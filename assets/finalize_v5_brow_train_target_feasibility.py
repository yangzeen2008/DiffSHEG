# -*- coding: utf-8 -*-
"""Publish verified E100 outcomes and preserve the fixed candidate decision."""
import hashlib
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-continuous-target-feasibility.md'
LABELS=('gt','hard_full','taper_full','taper_bounded')


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    s,p,v,run=[read(n) for n in ('summary.json','protocol.json','verification.json','report.json')]
    assert v['status']=='PASS' and read('visual_review.json')['status']=='PASS'
    assert read('feasibility_bound.json')['status']=='PASS'
    interpretation=(OUT/'interpretation.md').read_text(encoding='utf-8').strip()
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==expected,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    assert digest(OUT/'train_rolling.npy')==run['output_sha256']
    metrics=s['metrics'];decision='通过离线筛查' if v['candidate_passed'] else '未通过离线筛查'
    specs=[('提交区眉毛RMSE','commit_brow_rmse'),('最差单窗眉毛RMSE','per_window_commit_brow_rmse_max'),
        ('全脸RMSE（仅改眉毛）','commit_face_rmse'),('入口眉毛jerk RMS','boundary_jerk_rms'),
        ('全部未来终点jerk / GT','future_jerk_ratio'),('提交区变化幅度 / GT','commit_amplitude_ratio'),
        ('目标系数最小值','coefficient_min'),('目标系数最大值','coefficient_max')]
    rows=['| '+title+' | '+' | '.join(f'{metrics[k][key]:.5f}' for k in LABELS)+' |' for title,key in specs]
    names={'range':'系数范围','fidelity':'每窗保真','entry_derivatives':'入口差分','lookahead':'前视恢复','coverage':'偏移覆盖','future_jerk':'未来jerk','amplitude':'变化幅度'}
    gate_rows=[]
    for title,g in [('全局',s['global_gates'])]+[(str(x['start']),x['gates']) for x in s['chains']]:
        gate_rows.append('| '+title+' | '+' | '.join('通过' if g['checks'][k] else '**失败**' for k in names)+' |')
    chain_rows=[]
    for chain in s['chains']:
        m=chain['metrics']['taper_bounded'];g=chain['gates']
        chain_rows.append(f"| {chain['start']} | {chain['delta_rms']:.5f} | {chain['scale_median']:.4f} | {100*g['retained_mean_energy']:.2f}% | {m['commit_brow_rmse']:.5f} | {m['future_jerk_ratio']:.4f} | {m['commit_amplitude_ratio']:.4f} |")
    retained=s['global_gates']['retained_mean_energy']
    result=f'''
## 结果与固定判定

{interpretation}

**固定候选{decision}。** 此判定按采样前的协议执行，没有调整回落长度、范围、误差上限、覆盖率或jerk门槛。模型权重未更新。

| 指标 | 原GT | 原偏移硬回接 | 原偏移渐回 | 受约束渐回 |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

这些数字评价的是离线构造目标，相对原GT的偏差不是候选模型误差；受约束目标曲线更平滑也不意味着生成模型已经改善。前三阶导数在物理表情系数空间计算，jerk表中采用每帧三阶差分单位，比例不受15FPS换算影响。全部未来终点包含20–33帧，入口单列20–22帧。

![固定四种目标的可行性](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/target_feasibility.png)

## 全局与每条训练链的门槛

| 范围 | 系数范围 | 每窗保真 | 入口差分 | 前视恢复 | 偏移覆盖 | 未来jerk | 变化幅度 |
|---|---|---|---|---|---|---|---|
{chr(10).join(gate_rows)}

| 训练起点 | 原均值偏移RMS（物理） | 缩放系数中位数 | 保留偏移平方能量 | 提交眉毛RMSE | 未来jerk/GT | 变化幅度/GT |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(chain_rows)}

全局均值残差RMS为{s['train_mean_residual_rms_physical']:.5f}；全局仅保留{retained*100:.2f}%的偏移平方能量。缩放系数最小/25%/中位/75%/最大分位依次为{' / '.join(f'{s["scale_quantiles"][str(q)]:.4f}' for q in (0,.25,.5,.75,1))}。{s['zero_or_tiny_scale_windows']}/76窗的缩放系数小于1e-4；{s['binding_range_windows']}/76窗中，系数范围比保真上限更严格。没有剔除这些失败或几乎零扰动窗口。

## 生产接口与核验

实际FM训练方法的两次无网络回调核对了新旧接线：传候选完整目标时，未来保持候选；只改变历史、仍传原GT时，未来仍是原GT。两者未来最大归一化差为{s['training_contract']['old_prefix_only_path_future_difference_max_normalized']:.6g}。候选端点的预言机FM与表情时序误差均为零，只证明接口表达一致，不证明模型能学好。该候选未接入生产训练路径。

80个原模型训练集输出全部有限，76份后续前缀逐值等于上窗10–29帧；全部离线目标的非眉毛维度和四个前视帧逐值不变。六项构造检查、真实训练接口检查及71项源码、输入与模型身份检查通过。数值核验通过与候选质量门槛通过是两个不同状态，不能混用。

原模型采样{run['elapsed_seconds']:.2f}秒，20次batch4生产调用，CUDA分配峰值{run['peak_allocated_mib']:.2f}MiB；离线分析{v['cpu_seconds']:.2f}秒。采样低于600秒/8192MiB上限，无失败重试；零优化器、零参数更新，当前无采样或训练在运行。全程未读取预留确认链输出。

图表已实际查看；展示的是目标与原GT比较，不是候选生成、人脸动画、自然度或音唇同步认证。原report.json保留`COMPLETE_PENDING_OFFLINE_TARGETS`，最终status.json及completion.json更新为审计完成状态，并单独记录候选是否过门槛。

- [完整指标、逐链门槛与76窗剂量](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/summary.json)
- [核验回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/verification.json)
- [生产接口检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/training_contract.json)
- [原模型采样回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/report.json)
- [离线目标数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/offline_targets.npz)
- [图表检查](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/visual_review.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_train_target_feasibility_v1/completion.json)
'''
    text=RECORD.read_text(encoding='utf-8');pending='尚未产生训练集候选可行性结论。'
    assert pending in text and '## 结果与固定判定' not in text
    intro=f'用户在E-099后要求“好继续推进”，本轮完成E-100。**固定连续恢复候选{decision}；受约束后保留偏移能量{retained*100:.2f}%，未来jerk为{metrics["taper_bounded"]["future_jerk_ratio"]:.3f}×GT。四段train80窗、76份历史及71项源码核验完成，零参数更新。**'
    text=text.replace(text.splitlines()[2],intro,1).replace(pending,result.strip())
    RECORD.write_text(text+'\n',encoding='utf-8')
    short=f'**E-100完成：眉毛连续目标{decision}**。四段train80窗/76份历史核验；受约束后仅保留偏移能量{retained*100:.2f}%，未来jerk{metrics["taper_bounded"]["future_jerk_ratio"]:.3f}×GT。门槛未调整，零参数更新；数值核验通过不代表候选通过。'
    for path,link in [(ROOT/'PROGRESS.md','paper-workbench/records/2026-09-25-v5-brow-continuous-target-feasibility.md'),(ROOT/'paper-workbench/tasks.md','records/2026-09-25-v5-brow-continuous-target-feasibility.md')]:
        lines=path.read_text(encoding='utf-8').splitlines();indices=[i for i,l in enumerate(lines) if l.startswith('> **E-100进行中')];assert len(indices)==1
        lines[indices[0]]='> '+short+f'下一项先复用80窗定位偏移起始与积累，停止同类渐回短训；见[完整结果与下一步]({link})。'
        path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/experiments.md';lines=path.read_text(encoding='utf-8').splitlines();i=next(i for i,l in enumerate(lines) if l.startswith('| E-100 |'))
    lines[i]=f'| E-100 | 训练集眉毛连续恢复目标可行性 | 同E14四段train80窗；固定均值渐回与范围/保真约束 | 受约束保留偏移能量{retained*100:.2f}%，未来jerk{metrics["taper_bounded"]["future_jerk_ratio"]:.3f}×GT；候选{decision}，71项源码核验 | [四种目标、逐链门槛及回执](records/2026-09-25-v5-brow-continuous-target-feasibility.md) | 离线目标诊断，不是候选模型质量或一般不可行性证明 | **完成；零参数更新** |'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';text=path.read_text(encoding='utf-8');i=text.index('- [x] E-099完成')
    text=text[:i]+f'- [x] E-100完成训练集眉毛连续目标检查：80窗采样、76份历史及完整目标/损失核验，固定候选{decision}；保留所有逐链和负结果，零训练更新。[记录](records/2026-09-25-v5-brow-continuous-target-feasibility.md)。\n'+text[i:];path.write_text(text,encoding='utf-8')
    path=ROOT/'paper-workbench/records/README.md';text=path.read_text(encoding='utf-8');i=text.index('| R-2026-09-25-097 |')
    text=text[:i]+f'| R-2026-09-25-098 | 2026-09-25 | [训练集眉毛连续目标可行性](2026-09-25-v5-brow-continuous-target-feasibility.md) | E-100、E-099、用户继续授权 | 固定候选{decision}；80窗/76份历史核验，范围/保真约束后偏移能量{retained*100:.2f}%，零更新 |\n'+text[i:];path.write_text(text,encoding='utf-8')
    completion={'status':'COMPLETE_VERIFIED_NOT_PRODUCTION','local_time':time.strftime('%Y-%m-%d %H:%M:%S'),
        'verification':'PASS','candidate_passed':v['candidate_passed'],'chart_review':'PASS','sampled_windows':80,
        'conditioned_windows':76,'source_count':71,'parameter_updates':0,'default_changed':False,
        'active_sampling':False,'training_started':False,'summary_sha256':digest(OUT/'summary.json'),
        'raw_report_sha256':digest(OUT/'report.json'),
        'feasibility_bound_sha256':digest(OUT/'feasibility_bound.json'),
        'visual_review_sha256':digest(OUT/'visual_review.json'),
        'interpretation_sha256':digest(OUT/'interpretation.md'),'record':str(RECORD)}
    write('completion.json',completion);write('status.json',{'stage':completion['status'],'candidate_passed':v['candidate_passed'],'active_sampling':False,'completion':'completion.json'})
    print(json.dumps(completion,ensure_ascii=False))


if __name__=='__main__':main()
