# -*- coding: utf-8 -*-
"""Document E105's bounded train-mode bridge/parameter-gradient comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-expression-bridge-gradients.md'
MODES=('noisy_gt','noisy_generated')
TIMES=(.02,.22,.8)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate():
    p=read(OUT/'protocol.json')
    for rel,expected in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==expected,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    s=read(OUT/'summary.json')
    assert s['status']=='COMPLETE_NUMERICS_VERIFIED' and len(s['rows'])==12
    assert read(OUT/'completion.json')['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    assert digest(OUT/'summary.json')==read(OUT/'completion.json')['summary_sha256']
    return p,s

def cells(rows):
    grid={}
    for mode in MODES:
        for t in TIMES:
            a=[x for x in rows if x['mode']==mode and x['fm_time']==t]
            assert len(a)==2 and {x['offset'] for x in a}=={1,10}
            raise_loss=sum(x['weights']['raise3'] for x in a)
            entry=sum(sum(v for k,v in x['parts'].items() if '/raise3/entry' in k) for x in a)
            grid[mode,t]={'loss':raise_loss/2,'entry_share':entry/raise_loss,
                          'grad_ratio':float(np.mean([x['parameter_gradients']['raise3']['relative_to_main'] for x in a])),
                          'cos_main':float(np.mean([x['parameter_gradients']['raise3']['cosine_to_main'] for x in a])),
                          'main':float(np.mean([x['weights']['main'] for x in a]))}
    return grid

def draft():
    p,s=validate()
    assert not (OUT/'published.json').exists(),'Preserve published evidence'
    grid=cells(s['rows'])
    fig,axes=plt.subplots(1,2,figsize=(11.5,4),layout='constrained')
    colors={'noisy_gt':'#2563eb','noisy_generated':'#e49b22'}
    for mode,label in [('noisy_gt','Noisy GT history'),('noisy_generated','Noisy generated history')]:
        x=np.asarray(TIMES);values=[grid[mode,t]['entry_share'] for t in TIMES]
        axes[0].plot(x,np.asarray(values)*100,'o-',color=colors[mode],label=label,lw=2.3)
        axes[1].plot(x,[grid[mode,t]['grad_ratio'] for t in TIMES],'o-',color=colors[mode],label=label,lw=2.3)
        for t,v in zip(TIMES,values):axes[0].annotate(f'{100*v:.1f}%',(t,100*v),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    axes[0].set(xlabel='FM bridge time t',ylabel='Share of brow-raise temporal loss (%)',title='Entry endpoints 20–22 / all 14 free endpoints',ylim=(0,100),xticks=TIMES)
    axes[1].set(xlabel='FM bridge time t',ylabel='Brow gradient / main FM',title='Brow-raise temporal term relative to main FM',yscale='log',xticks=TIMES)
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('E105 | E14 train-mode bridge | four known training chains, offsets 1 and 10 | 12 paired calls',fontsize=11)
    fig.savefig(OUT/'bridge_comparison.png',dpi=170);plt.close(fig)
    table=[]
    for t in TIMES:
        for mode,cn in [('noisy_gt','真值历史+噪声'),('noisy_generated','生成历史+同一噪声')]:
            q=grid[mode,t]
            table.append(f"| {t:.2f} | {cn} | {q['loss']:.5f} | {q['entry_share']:.2%} | {q['grad_ratio']:.5%} | {q['cos_main']:.3f} |")
    detail=[]
    for off in (1,10):
        for mode,cn in [('noisy_gt','真值'),('noisy_generated','生成')]:
            x=next(v for v in s['rows'] if v['offset']==off and v['mode']==mode and v['fm_time']==.8)
            detail.append(f"| {off} | {cn} | {x['raise3_entry_share']:.2%} | {x['parameter_gradients']['raise3']['relative_to_main']:.4%} | {x['parameter_gradients']['raise3']['cosine_to_main']:.3f} |")
    report=f'''# R-2026-09-25-103：真实训练式桥接状态下的抬眉损失与参数梯度

关联 **E-105**，承接[E-104固定输出审计](2026-09-25-v5-expression-group-gradients.md)。使用原E14低学习率模型和E-100的四条已知训练链，固定每链第1、第10窗；配对真值历史与上一窗模型生成历史，并在相同音频、GT未来、0.02历史噪声、桥接噪声与训练模式随机流下检查`t=0.02/0.22/0.80`。共2批×3时间×2历史=12次实际网络前向，无新ODE、优化器、参数更新或权重保存。

## 主要发现

在这两个位置，训练常见的真值历史与自身生成历史的信号确有差别。高时间`t=.80`时，抬眉时序损失的接缝前三帧占比由真值历史的**5.05%**升为生成历史的**78.66%**，损失均值由0.2424升为1.1571；两批中生成历史的接缝占比分别为83.1%和70.1%。低时间`t=.02`时，两种历史的抬眉辅助项相对主FM在所查表情参数上的梯度范数均约为主项的**0.005%**，`t=.80`则分别约为2.28%和3.21%。

这说明E-104看到的接缝集中，至少在某些真实桥接状态中与生成历史有关；也说明实际训练主用的GT扰动历史未覆盖本轮高`t`生成历史的主要误差形态。它仍不是修复候选的收益证据，也不能把低`t`辅助梯度弱直接判为Flow Matching实现错误：`x_hat0=x_t-t·v_theta`本来就带`t`因子。

## 预设口径与成对结果

- E14 checkpoint身份见[冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/protocol.json)；实际`DDPMTrainer_beat.forward`与`FlowMatching.training_losses`执行单次桥接，在内部抽取时间的位置强制三档`t`。模型保持训练模式，BatchNorm等buffer每格恢复；终态模型哈希与起点一致。
- 输入从E-100冻结数组取得，两个固定位置的每项音频、特征、GT和说话人ID又逐值核对了现存BeatDataset。语义权重取实际数据，Huber项遵循正式训练表达式。已知历史两种模式均为条件样本；正式训练约20%的无条件分支不在本次对照。
- 抬眉/压眉/其余分组保留B=4、14自由终点、51通道的原分母；接缝/段内/前视为3/7/4终点。表情项直接调用真实训练器方法，分解后逐项回到原值。
- 参数梯度只取表情分支的输入映射、第一层自注意力query和最终输出映射三个矩阵；表中范数比和方向是**这三个矩阵的拼接向量**，不是全模型梯度、Adam更新或闭环输出。主FM和Huber的比较项按正式源码公式、mask与语义权重重建；手势时序、tail等未纳入范数分母。

| FM时间 | 历史条件 | 抬眉加权loss（两批均值） | 接缝占抬眉loss（合并平方误差） | 抬眉参数梯度/主FM参数梯度 | 与主FM梯度余弦（两批均值） |
|---:|---|---:|---:|---:|---:|
{chr(10).join(table)}

![真实桥接状态两种历史的损失位置与梯度](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/bridge_comparison.png)

`t=.22`存在位置差异：第1窗的生成历史接缝占68.1%，第10窗只占19.7%，后一窗与真值历史相近。因此不能把高`t`观察概括成所有时间和所有片段均有同样接缝失配。高`t`的逐批值如下。

| 每链窗口偏移 | 历史 | 抬眉接缝loss占比 | 抬眉参数梯度/主FM | 抬眉与主FM参数梯度余弦 |
|---:|---|---:|---:|---:|
{chr(10).join(detail)}

低`t`的主FM项梯度相对较大，而表情项经`x_hat0`的梯度会随`t`缩小；前述比值只在所选矩阵和当前12格成立。高`t`时生成历史也把主FM损失均值从约261.6提高到497.6，所以上述绝对抬眉损失增长不能直接推出其优化优先级按同倍数提高。梯度余弦在本次大多为较小正数，不能据此推断正式优化完全没有冲突或一定协同。

## 判断与下一项

E-103已经显示抬眉段内jerk也偏高且窗内幅度不足；E-105没有提供一个可直接应用的接缝平滑权重。E-100的固定均值渐回目标违反保真/范围约束，E-102的线性音频基线未通过固定检查。因此不复活这几种候选，也不把当前表情辅助权重整体放大。

下一项应先形成**可证伪的条件历史训练单元**：固定同一E14模型、同一四链自身历史，构造一个仅改变历史输入来源的离线训练示例，但未来目标必须先通过范围、接缝jerk、窗内幅度和均值保真约束；与原训练式GT历史示例做输出及所选参数梯度方向对照。若无法构造同时满足这些约束的未来目标，应明确停止这条历史替换短训路线，转向显式基线/动态分支或长期状态建模。该下一项尚未执行，也不等于现有训练方案被准入。

## 核验与证据

12/12格完成，源码及输入76项哈希复核，训练/生成历史的GT、音频与随机流配对；真实方法与分组标量逐项一致，抬眉三区域参数梯度和等于抬眉总参数梯度；模型终态哈希保持不变。用时{s['wall_seconds']:.2f}秒，CUDA峰值{s['peak_allocated_mib']:.1f}MiB，小于5500MiB上限。本次4条训练片段×2位置不代表独立人群或可部署效果。

- [全部12格和梯度](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/summary.json)
- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/protocol.json)
- [原始脚本](../../assets/audit_v5_expression_bridge_gradients.py) / [快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/analysis_source.zip)
- [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/expression_bridge_gradients_v1/completion.json)
'''
    RECORD.write_text(report,encoding='utf-8')
    print('E105 draft record and plot ready')

def finalize():
    p,s=validate()
    assert RECORD.exists() and read(OUT/'visual_review.json')['status']=='PASS'
    assert not (OUT/'published.json').exists()
    line='> **E-105完成：生成历史下的训练式抬眉接缝失配**。E14真实训练模式12次配对前向零更新：高t抬眉接缝loss占比GT历史5.05%→生成历史78.66%；低t抬眉项在所查表情参数上仅主FM梯度约0.005%。模型身份及76源码核验通过；不把局部梯度当修复效果。下一项先筛历史条件的未来目标可行性，尚未执行。见[训练式桥接与梯度](paper-workbench/records/'+RECORD.name+')。\n\n'
    path=ROOT/'PROGRESS.md';text=path.read_text(encoding='utf-8');assert '**E-105完成' not in text
    marker='\n\n';at=text.index(marker)+len(marker);path.write_text(text[:at]+line+text[at:],encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';text=path.read_text(encoding='utf-8');assert '**E-105完成' not in text
    marker='## 进行中 / 下一步\n\n';assert marker in text
    text=text.replace(marker,marker+line.replace('paper-workbench/records/','records/'),1)
    text=text.replace('## 已完成\n\n','## 已完成\n\n- [x] E-105完成E14真实训练式桥接与表情分组参数梯度：12格配对、76源码、模型权重不变；对照GT/生成历史及低/高FM时间。[记录](records/'+RECORD.name+')。\n',1)
    path.write_text(text,encoding='utf-8')
    edits=[(ROOT/'paper-workbench/experiments.md','|---|---|---|---|---|---|---|\n',
      f'| E-105 | E14训练式表情桥接/梯度 | 四条train链×固定2位置×3时间×2历史，12次配对网络调用 | 高t生成历史抬眉接缝loss78.66% vs GT历史5.05%；低t所选参数梯度仅主FM约0.005% | [实际桥接、逐格梯度](records/{RECORD.name}) | 小样本选择矩阵诊断，非全参数更新或修复效果 | **完成；零更新** |\n'),
      (ROOT/'paper-workbench/records/README.md','|---|---|---|---|---|\n',
      f'| R-2026-09-25-103 | 2026-09-25 | [E14真实训练式桥接与抬眉参数梯度]({RECORD.name}) | E-105、E-104、继续授权 | 12次E14训练模式成对前向，历史条件与FM时间差异；76源码核验，零更新 |\n')]
    for path,marker,row in edits:
        txt=path.read_text(encoding='utf-8');assert row not in txt and marker in txt
        path.write_text(txt.replace(marker,marker+row,1),encoding='utf-8')
    write('published.json',{'status':'PUBLISHED_WORKBENCH_DESCRIPTIVE','time':time.strftime('%Y-%m-%d %H:%M:%S'),
         'record_sha256':digest(RECORD),'plot_sha256':digest(OUT/'bridge_comparison.png'),
         'summary_sha256':digest(OUT/'summary.json'),'source_count':len(p['source_hashes'])})
    print('E105 workbench published')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('draft','finalize'))
    a=parser.parse_args();draft() if a.action=='draft' else finalize()
