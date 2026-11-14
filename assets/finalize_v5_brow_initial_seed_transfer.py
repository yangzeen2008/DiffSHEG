# -*- coding: utf-8 -*-
"""Publish E107's seed and one-step history evidence, no repair claim."""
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
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-initial-seed-transfer.md'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(n,v):(OUT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate():
    p=read(OUT/'protocol.json')
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    s=read(OUT/'summary.json');v=read(OUT/'independent_verification.json');c=read(OUT/'completion.json')
    assert v['status']=='PASS' and c['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    assert v['summary_sha256']==c['summary_sha256']==digest(OUT/'summary.json')
    assert c['bias_arrays_sha256']==digest(OUT/'bias_arrays.npz')
    return p,s,v

def draft():
    p,s,v=validate()
    assert not (OUT/'published.json').exists()
    colors=['#2563eb','#e49b22','#0e9e75','#9b62d1']
    fig,ax=plt.subplots(figsize=(7.8,5.5),layout='constrained')
    for ci,chain in enumerate(s['per_chain']):
        rows=[row for row in s['sample_rows'] if row['chain_start']==chain['chain_start']]
        x=[row['window_0']['mean_bias_rms'] for row in rows]
        y=[row['window_1']['mean_bias_rms'] for row in rows]
        ax.scatter(x,y,label=str(chain['chain_start']),color=colors[ci],s=65)
        for n,(u,w) in enumerate(zip(x,y)):
            ax.annotate(str(n),xy=(u,w),xytext=(4,3),textcoords='offset points',fontsize=8)
    ax.plot([0,.56],[0,.56],ls='--',color='#777',lw=1)
    ax.set(xlim=(0,.56),ylim=(0,.56),xlabel='First-window brow mean-bias RMS (point labels: seeds 0–4)',
           ylabel='Second-window brow mean-bias RMS',
           title='Original E14: five fixed first-window seeds, same second-window RNG')
    ax.grid(alpha=.2);ax.legend(title='Train chain start',fontsize=9)
    fig.savefig(OUT/'seed_transfer.png',dpi=170);plt.close(fig)
    table=[]
    for ch in s['per_chain']:
        a,b=ch['window_0'],ch['window_1']
        table.append(f"| {ch['chain_start']} | {a['bias_rms_of_seed_mean']:.3f} | {a['between_seed_bias_rms']:.3f} | {b['bias_rms_of_seed_mean']:.3f} | {b['between_seed_bias_rms']:.3f} | {ch['seed_perturbation_projection_first_to_second']:.3f} |")
    sample=[]
    for chain in s['per_chain']:
        for row in (x for x in s['sample_rows'] if x['chain_start']==chain['chain_start']):
            sample.append(f"| {row['chain_start']} | {row['seed']} | {row['window_0']['mean_bias_rms']:.3f} | {row['window_1']['mean_bias_rms']:.3f} | {row['window_0']['within_window_amplitude_ratio']:.2f} | {row['window_1']['within_window_amplitude_ratio']:.2f} |")
    text=f'''# R-2026-09-25-105：首窗随机性与第二窗眉毛偏差传递

关联 **E-107**，承接[E-106生成历史目标可行性](2026-09-25-v5-brow-history-target-feasibility.md)以及[E-101首窗/后段时序](2026-09-25-v5-brow-bias-chronology.md)。本轮使用同一E14低学习率原模型、四条已知训练链，只生成前两窗。第一窗分别固定五个随机种子，第二窗每次都重置为同一个原始随机种子`100926`，使用该次第一窗真实输出的10–29帧作为20帧已知历史。原E-100的种子`100925`作为逐值回放控制，另外四种子事先固定。共10次批采样：2次原输出回放、8次新输出；零参数更新。

## 结论

单次首窗不能代表这些片段的眉毛起始偏差。例如6100链首窗五种子的均值偏差RMS从**0.024到0.467**；22100链从**0.101到0.540**。合并四链，把每链五个首窗偏差分解为种子均值与围绕均值的变化，两者RMS分别为**0.1694与0.1602**，平方能量占52.79%/47.21%。这里的比例只是五固定种子的偏差统计，不是实际抖动的成因百分比或模型整体方差。

第二窗随机流固定后，这些首窗引出的偏差差异仍明显存在：合并的种子扰动在第二窗对第一窗的投影系数**0.855**、方向余弦**0.962**；四链系数为0.495–0.911。因为第二窗输入改变的是第一窗**全部192维**历史，不能把传递全部归因于眉毛，也不能把单步投影称为系统反馈增益、稳定性特征根或长链必然增长。E-101已见两链早期误差增长、两链减轻，此处的两窗敏感性与那项非单调结果相容。

## 固定数据与核验方式

- 仍用生产RK4/50、20历史+10提交+4前视、FP32确定性配置；第一窗无历史，第二窗仅复制本次第一窗10–29帧。无后处理。音频、GT、说话人及第二窗噪声在五种子间不变。
- `100925→100926`两窗对原E-100输出的**全192维逐值差为0**；后续20帧历史复制也是逐值相同。其它四种子没有依据结果筛选或重跑。
- 每窗只以新提交20–29帧物理眉毛五维计算相对同帧GT的均值偏差；不混入复制前缀或前视帧。二次分解恒等式与第二窗投影由独立脚本重算。

| 链起点 | 首窗种子平均偏差RMS | 首窗种子差异RMS | 第二窗种子平均偏差RMS | 第二窗种子差异RMS | 首→次窗扰动投影 |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

合并四链，第二窗种子平均偏差RMS为**0.1434**、种子差异RMS为**0.1423**。第一窗的种子差异并未在第二窗消失，但不能从两个窗口推导长期轨迹。即使某种子均值误差较小，窗内变化幅度可能过强或不足；因而不将种子搜索作为解决方案。

![五种子首窗与第二窗眉毛均值偏差](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/seed_transfer.png)

| 链起点 | 首窗随机种子 | 首窗均值偏差RMS | 第二窗均值偏差RMS | 首窗窗内幅度/GT | 第二窗窗内幅度/GT |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(sample)}

## 下一项与证据边界

下一项在这批**已经生成的五种子首窗**上，对第二窗历史做眉毛五维局部替换，固定其余187维为同一参照种子的历史、同一第二窗噪声与音频，和本轮完整历史变化配对。它能估计短时眉毛历史本身的贡献；仍需保留人物表情幅度、均值和全脸/手势保真，不能因眉毛偏差下降就放行。该局部干预尚未执行。

四条训练片段、五种子、两窗不足以给出人口统计区间或真实自然度结论；原始E14模型仍未达到减抖与保真双门槛。未读取预留确认链，未选最好种子当作验证成绩。本轮只描述随机初始化在首窗引入的差异，以及它在固定第二窗噪声下通过整个历史条件传递的局部效应。

10次采样用时{read(OUT/'run.json')['wall_seconds']:.1f}秒，CUDA分配峰值{read(OUT/'run.json')['peak_allocated_mib']:.1f}MiB，小于预设2048MiB；模型终态哈希未变。78项源码和输入哈希、GT重叠、偏差平方恒等式及投影复算通过。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/protocol.json)
- [原始两窗输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/predictions.npy)
- [逐种子/逐链指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/summary.json) / [偏差数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/bias_arrays.npz)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/independent_verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/completion.json)
- [采样/分析脚本](../../assets/probe_v5_brow_initial_seed_transfer.py) / [脚本快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_initial_seed_transfer_v1/analysis_source.zip)
'''
    RECORD.write_text(text,encoding='utf-8')
    print('E107 draft and chart ready')

def finalize():
    p,s,v=validate();assert RECORD.exists() and read(OUT/'visual_review.json')['status']=='PASS'
    assert not (OUT/'published.json').exists()
    line='> **E-107完成：首窗随机性与次窗偏差传递**。四链×五固定种子×两窗，原两窗全192维精确回放；首窗种子平均偏差/种子差异RMS=0.1694/0.1602，次窗固定噪声下种子扰动投影0.855（仅局部历史敏感性）。8次新推理、2次回放、零更新；78源码及独立重算通过。下一项隔离眉毛历史五维影响，尚未执行。见[完整记录](paper-workbench/records/'+RECORD.name+')。\n\n'
    path=ROOT/'PROGRESS.md';txt=path.read_text(encoding='utf-8');assert '**E-107完成' not in txt
    at=txt.index('\n\n')+2;path.write_text(txt[:at]+line+txt[at:],encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';txt=path.read_text(encoding='utf-8');assert '**E-107完成' not in txt
    marker='## 进行中 / 下一步\n\n';assert marker in txt
    txt=txt.replace(marker,marker+line.replace('paper-workbench/records/','records/'),1)
    txt=txt.replace('## 已完成\n\n','## 已完成\n\n- [x] E-107完成四链五种子两窗首窗偏差/次窗传递：两窗原输出精确回放，8次新推理、零更新；独立种子分解和历史复制核验。[记录](records/'+RECORD.name+')。\n',1)
    path.write_text(txt,encoding='utf-8')
    for path,marker,row in [(ROOT/'paper-workbench/experiments.md','|---|---|---|---|---|---|---|\n',
      f'| E-107 | 首窗随机性与下一窗历史敏感性 | 四条train链五固定种子，原2窗回放+8新批采样，第二窗噪声固定 | 首窗种子平均偏差/差异RMS0.169/0.160；次窗种子扰动投影0.855，历史全192维变化 | [逐种子结果与核验](records/{RECORD.name}) | 两窗局部效应，非眉毛单独因果贡献或稳定性定理 | **完成；零更新** |\n'),
      (ROOT/'paper-workbench/records/README.md','|---|---|---|---|---|\n',
      f'| R-2026-09-25-105 | 2026-09-25 | [首窗随机性与次窗偏差传递]({RECORD.name}) | E-107、E-106、继续授权 | 5种子两窗，原始精确回放；首窗种子差异明显传入次窗，78源码/独立核验，零更新 |\n')]:
        txt=path.read_text(encoding='utf-8');assert marker in txt and row not in txt
        path.write_text(txt.replace(marker,marker+row,1),encoding='utf-8')
    write('published.json',{'status':'PUBLISHED_VERIFIED_DESCRIPTIVE','time':time.strftime('%Y-%m-%d %H:%M:%S'),
       'source_count':len(p['source_hashes']),'record_sha256':digest(RECORD),
       'plot_sha256':digest(OUT/'seed_transfer.png'),'summary_sha256':digest(OUT/'summary.json')})
    print('E107 workbench published')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('draft','finalize'))
    a=parser.parse_args();draft() if a.action=='draft' else finalize()
