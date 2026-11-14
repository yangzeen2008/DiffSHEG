# -*- coding: utf-8 -*-
"""Publish E104's bounded output-gradient audit without claiming training gains."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1'
RECORD = ROOT / 'paper-workbench/records/2026-09-25-v5-expression-group-gradients.md'
GROUPS = ('raise3', 'down2', 'other46')
LABELS = ('Brow raise (3)', 'Brow down (2)', 'Other face (46)')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate():
    p = read(OUT/'protocol.json')
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/rel) == expected, rel
    assert read(OUT/'verification.json')['status'] == 'PASS'
    return p


def draft():
    validate()
    assert not (OUT/'completion.json').exists(), 'Preserve completed evidence'
    s = read(OUT/'summary.json'); groups = s['groups']['pooled']
    colors = ['#2563eb', '#e49b22', '#75879b']
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    x = np.arange(3)
    for offset, key, label, color in [(-.24,'loss_share','Loss share','#2563eb'),
                                     (0,'normalized_gradient_energy_share','Gradient energy (normalized)','#e49b22'),
                                     (.24,'physical_gradient_energy_share','Gradient energy (physical)','#75879b')]:
        bars = axes[0].bar(x+offset, [100*groups[g][key] for g in GROUPS], .23, label=label, color=color)
        axes[0].bar_label(bars, fmt='%.1f', fontsize=8, padding=2)
    axes[0].set(xticks=x, xticklabels=LABELS, ylabel='Share (%)', ylim=(0,108), title='Weighted expression loss and output gradients')
    axes[0].legend(fontsize=8, loc='upper left')
    bottom = np.zeros(3)
    for region,color in zip(('entry','interior','lookahead'), colors):
        values = np.array([100*sum(v for k,v in s['parts'].items() if '/'+g+'/' in k and k.endswith('/'+region))/groups[g]['loss_contribution'] for g in GROUPS])
        bars = axes[1].bar(x, values, .65, bottom=bottom, color=color, label=region)
        axes[1].bar_label(bars, labels=[f'{v:.1f}%' for v in values], label_type='center', color='white', fontsize=9)
        bottom += values
    axes[1].set(xticks=x, xticklabels=LABELS, ylabel='Within-group loss share (%)', ylim=(0,112), title='Endpoint regions: 3 entry / 7 interior / 4 lookahead')
    axes[1].legend(ncol=3, fontsize=8, loc='upper center')
    for offset,key,label,color in [(-.18,'within_window_amplitude_ratio','Centered amplitude / GT','#2563eb'),
                                   (.18,'commit_jerk_ratio','Raw jerk / GT','#e49b22')]:
        bars=axes[2].bar(x+offset,[groups[g][key] for g in GROUPS],.35,label=label,color=color)
        axes[2].bar_label(bars,fmt='%.2f',fontsize=9,padding=2)
    axes[2].axhline(1,color='#555',linestyle='--',linewidth=1)
    axes[2].set(xticks=x,xticklabels=LABELS,ylabel='Ratio',ylim=(0,1.9),title='Low amplitude can coexist with high jerk')
    axes[2].legend(fontsize=8,loc='upper left')
    fig.suptitle('E104 | 76 known training windows | actual expression-loss formula on fixed raw outputs | no model updates', fontsize=12)
    fig.savefig(OUT/'loss_groups.png',dpi=170)
    plt.close(fig)
    rows=[];regions=[];chains=[]
    chinese={'raise3':'抬眉三维','down2':'压眉两维','other46':'其余46维'}
    for g in GROUPS:
        r=groups[g]
        rows.append(f"| {chinese[g]} | {r['loss_contribution']:.6f} | {r['loss_share']:.2%} | {r['normalized_gradient_energy_share']:.2%} | {r['physical_gradient_energy_share']:.2%} | {r['within_window_amplitude_ratio']:.3f} | {r['commit_jerk_ratio']:.3f} |")
        shares=[sum(v for k,v in s['parts'].items() if '/'+g+'/' in k and k.endswith('/'+region))/r['loss_contribution'] for region in ('entry','interior','lookahead')]
        regions.append(f"| {chinese[g]} | {shares[0]:.2%} | {shares[1]:.2%} | {shares[2]:.2%} | {r['lookahead_to_commit_gradient_norm_on_commit']:.3f} | {r['whole_vs_commit_gradient_cos_on_commit']:.3f} |")
    for chain,r in s['groups'].items():
        if chain=='pooled': continue
        r=r['raise3'];a=s['metric_alignment'][chain+'/raise3']
        chains.append(f"| {chain} | {r['gradient_cos_whole_gt']:.3f} | {r['within_window_amplitude_ratio']:.3f} | {a['raw_jerk_energy']['cosine_normalized']:.3f} | {a['centered_amplitude_energy']['cosine_normalized']:.3f} |")
    record=f'''# R-2026-09-25-102：表情分组损失与输出梯度审计

关联 **E-104**，承接[E-103真实抖动位置](2026-09-25-v5-brow-jitter-locations.md)。本轮复用E-100的四条训练链，分析全部76个有历史窗口；首窗4个无历史窗口不进入本轮统计。零新模型调用、零模型加载、零参数更新、零拟合。记录中的梯度均是独立输出张量上的导数，不是网络参数梯度或训练效果。

## 结论及其边界

没有发现表情时序损失漏接、抬眉信号消失或前视项明显抵消提交项。抬眉三维占51维的5.88%，却占表情时序损失11.20%、归一化输出梯度平方范数16.26%；仅凭51维平均不能认定它被淹没。这些比例不能证明实际训练信号已经足够：主FM、Huber、网络Jacobian、FM时间和优化器本轮均未纳入。

值得继续核查的是**目标口径与状态分布**。抬眉时序损失76.86%位于前三个新帧；实际历史条件目标与整段GT目标产生的抬眉梯度余弦仅0.608。四条链上，当前时序损失的局部输出下降方向同时减小jerk能量和窗内变化能量；而抬眉窗内幅度汇总仅为GT的73.35%。这不表示实际训练一定会压幅，也不证明现有损失写错，但不支持不加区分地继续放大权重。

## 实际源码、输入与单位

- [训练入口](../../models/flow_matching.py#L88)以condition历史替换`target_x0`前缀；未来仍是原GT，`pred_x0=x_t-t*v`。
- [训练器](../../trainers/ddpm_beat_trainer.py#L386)先固定预测历史，再调用[表情时序项](../../trainers/ddpm_beat_trainer.py#L870)，权重1000/500/100，分母为51通道。源码中的这三个方法及两个真实函数在本轮直接执行；未靠另写近似公式代替正式值。
- 真值和预测使用同一真实`face_std`恢复物理系数差分。51维分为前两维压眉、随后三维抬眉、其余46维；导数以每帧计，不乘15fps后仍套原权重。
- 固定历史为每窗真实输出的0–19帧。目标前20帧与该历史一致，未来20–33帧使用GT。每阶mask恰有14个自由终点，保留原始76样本×14终点×51维的分母，拆成接缝20–22、段内23–29、前视30–33。这里3/7/4支持与E-103只看提交的3/7支持不同。
- 将实际训练公式作用于最终滚动输出，是离线条件诊断；不能称为真实训练批次或桥接状态上的损失统计。正式训练多数使用GT加0.02扰动历史，而非本轮这批生成历史。

## 分组结果

| 组 | 加权loss | loss占比 | 归一化输出梯度平方范数占比 | 物理坐标梯度平方范数占比 | 窗内幅度/GT | 提交jerk/GT |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

梯度平方范数可跨互不重叠的通道分组相加。它不是梯度范数占比，也不是训练收益或抖动解释率。若归一化输出`z`与物理系数`c`满足`c=std*z+mean`，则`g_c=g_z/std`；归一化坐标做SGD时的物理位移却是`-std*g_z`。因此两类梯度份额不能混用。所有保存的梯度以B=76缩放，逐链仅切片，不重算成B=19的梯度。

![表情loss分组、位置与原始输出幅度](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/loss_groups.png)

| 组 | 接缝loss占本组 | 段内占比 | 前视占比 | 前视/提交项在提交帧的梯度范数比 | 总项与提交项在提交帧的梯度余弦 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(regions)}

前三个终点只占14个自由终点的21.43%，抬眉损失却有76.86%落在这里。但它不是E-103的真实jerk能量占比，不能把两种统计当成同一量。前视速度/加速度/jerk误差分别会影响第29/28/27帧起的输出；三阶前视梯度支持精确为27–33。这是有限差分反传的正常支持，不是前视泄漏错误。抬眉总项与提交项梯度余弦0.987，没有看到明显反转；不能据此排除参数共享或优化器中的冲突。

## 历史条件目标为什么不同于整段GT

设未来物理误差为`e=prediction-GT`。当前契约中，预测与目标使用相同固定历史，因此已知20帧上的误差被置为零。时序项比较的是`D^n([0_history, e_future])`；而对整段GT的导数误差是`D^n([history-GT_history, e_future])`。二者只在各阶跨接缝的导数上不同，段内逐值相同已核验。

例如整段仅相对GT平移常数时，真实导数没有变化；但只要未来仍有该均值偏差，当前损失在新旧交界会产生误差信号。相反，把未来精确设为GT时，当前表情时序loss可为零，即使固定历史到未来仍有实际跳变。本轮用真实函数验证了这个零loss目标；它是对[E-099目标契约](2026-09-25-v5-brow-training-coverage.md)的复核，不是新修复候选。

将目标历史换回整段GT，仅作为诊断对照：总表情时序loss从{s['total_loss']:.6f}变为{s['whole_gt_total_loss']:.6f}；抬眉梯度方向余弦0.608。不能比较这两个不同目标的数值后宣布后者更好，也不能直接替换训练目标。固定错误历史的可达性与未来保真仍受[E-100](2026-09-25-v5-brow-continuous-target-feasibility.md)所述约束。

## 输出下降方向与幅度风险

下面余弦均在归一化输出坐标中计算，正号表示负时序梯度会在无穷小输出变化下**降低**相应指标；物理坐标结果也保存在JSON中，符号一致。没有实际执行输出修正或参数更新。

| 链起点 | 条件目标/整段GT抬眉梯度余弦 | 抬眉窗内幅度/GT | 与提交原始jerk能量梯度余弦 | 与窗内变化能量梯度余弦 |
|---|---:|---:|---:|---:|
{chr(10).join(chains)}

汇总余弦：原始jerk能量0.444、窗内变化能量0.184、提交MSE0.223、每窗均值偏差MSE0.157。当前局部方向可同时降低真值误差和jerk，但也减少已不足的窗内变化。这是有限输出位置处的局部结果；不能外推为多步优化后的幅度、完整模型行为或感知质量。

## 下一项：只读核对真实训练状态，尚未执行

停止继续在当前固定输出上调权。下一项可将当前E14低学习率模型置于实际训练式桥接状态，固定四链窗口偏移1与10、FM时间0.02/0.22/0.80，对原训练式GT扰动历史和自身生成历史做配对。拟定上限为2批×3时间×2历史=12次单次网络前向及有限反向、10分钟、8GiB显存；不跑新ODE、不构造优化器、不更新权重，训练模式buffer逐格恢复并核验。

只回答：上述抬眉分组/位置现象是否在训练式`x_hat0`上仍出现，以及表情分支的有限参数梯度相对主FM/Huber是否不同。具体矩阵、随机流和停机规则需在运行前写入下一项冻结协议。既有[手势低t审计](2026-09-25-v5-main-fm-physical-gradient-priority.md)不能直接替代当前E14抬眉分组证据；也不能因旧结论重复放行已失败的全局加权。若没有新增可辨别机制，应停止同类微调而回到目标或条件设计。当前没有训练候选通过准入，也没有证据证明Flow Matching原理失效。

## 核验与证据

实际方法与分解公式的loss、输出梯度一致，三组×三区域之和还原总项；已知历史与141手势维梯度为零；前视支持和段内两目标一致性通过；六个固定方向的中心差分核验通过；零误差目标与常量偏移段内零导数检查通过。FP32/FP64最大梯度绝对差为5.84e-9。75项源码及输入哈希不变，CUDA未初始化，CPU数值分析{s['seconds']:.3f}秒。数值通过不表示模型质量过线。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/protocol.json)
- [完整逐项、逐链、逐系数指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/summary.json)
- [输出梯度与每窗分项数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/output_gradients.npz)
- [数值核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/verification.json)
- [实际执行脚本](../../assets/audit_v5_expression_group_gradients.py) / [冻结快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/analysis_source.zip)
- [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_group_gradients_v1/completion.json)
'''
    RECORD.write_text(record,encoding='utf-8')
    print('Draft report and plot ready for review')


def finalize():
    p=validate()
    assert read(OUT/'visual_review.json')['status']=='PASS'
    assert RECORD.exists() and not (OUT/'completion.json').exists()
    line='> **E-104完成：抬眉时序信号存在，76.86%集中在接缝**。抬眉占表情loss11.20%、归一化输出梯度平方范数16.26%；前视未明显反转提交方向。当前输出下降方向同时减jerk和局部幅度；仅输出审计，不是训练效果。75源码及数值核验通过，零模型调用/更新；下一项核对E14真实桥接状态，尚未执行。见[损失、梯度与边界]({link})。\n\n'
    for path,marker,link in [(ROOT/'PROGRESS.md','\n\n','paper-workbench/records/'+RECORD.name),
                             (ROOT/'paper-workbench/tasks.md','## 进行中 / 下一步\n\n','records/'+RECORD.name)]:
        text=path.read_text(encoding='utf-8'); assert '**E-104完成' not in text
        at=text.index(marker)+len(marker)
        text=text[:at]+line.format(link=link)+text[at:]
        if path.name=='tasks.md':
            text=text.replace('## 已完成\n\n','## 已完成\n\n- [x] E-104完成实际表情损失分组与输出梯度审计：76窗、75源码、精确分解/有限差分/FP32核验；区分接缝目标、前视支持和幅度风险，零模型调用/更新。[记录](records/'+RECORD.name+')。\n',1)
        path.write_text(text,encoding='utf-8')
    for path,marker,row in [
        (ROOT/'paper-workbench/experiments.md','|---|---|---|---|---|---|---|\n',f'| E-104 | 表情分组损失与输出梯度 | E100原76有历史窗；真实方法、3/2/46通道及3/7/4终点；零模型调用 | 抬眉loss11.20%、归一化梯度能量16.26%，76.86%集中接缝；局部下降同时减jerk/幅度 | [逐链分组、梯度与验证](records/{RECORD.name}) | 固定输出诊断，非参数梯度、实际训练或修复效果 | **完成；不改权重** |\n'),
        (ROOT/'paper-workbench/records/README.md','|---|---|---|---|---|\n',f'| R-2026-09-25-102 | 2026-09-25 | [表情分组损失与输出梯度]({RECORD.name}) | E-104、E-103、继续授权 | 抬眉信号存在且接缝集中；75源码与梯度核验，零模型调用/更新，未认定训练效果 |\n')]:
        text=path.read_text(encoding='utf-8'); assert row not in text
        assert marker in text; path.write_text(text.replace(marker,marker+row,1),encoding='utf-8')
    write('completion.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','time':time.strftime('%Y-%m-%d %H:%M:%S'),
          'source_count':len(p['source_hashes']),'conditional_windows':76,'model_calls':0,'model_loads':0,
          'parameter_updates':0,'training_admitted':False,'defaults_changed':False,
          'summary_sha256':digest(OUT/'summary.json'),'gradients_sha256':digest(OUT/'output_gradients.npz'),
          'record':str(RECORD),'record_sha256':digest(RECORD),'plot_sha256':digest(OUT/'loss_groups.png')})
    write('status.json',{'stage':'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print('E104 complete; workbench indexes updated')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('draft','finalize'))
    args=parser.parse_args();draft() if args.action=='draft' else finalize()
