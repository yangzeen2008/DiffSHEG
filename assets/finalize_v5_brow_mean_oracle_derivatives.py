# -*- coding: utf-8 -*-
"""Publish E111 95-window oracle-bias versus brow jerk read-only audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1'
RECORD=ROOT/'paper-workbench/records/2026-09-25-v5-brow-mean-oracle-derivative-audit.md'
LABELS=('baseline','brow_mean_gt','brow_gt')
NAMES={'baseline':'Archived history','brow_mean_gt':'GT mean only','brow_gt':'Entire GT brow history'}
COLORS={'baseline':'#64748b','brow_mean_gt':'#2563eb','brow_gt':'#0e9e75'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def write(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def validate():
    p,s,c,v=[read(OUT/name) for name in ('protocol.json','summary.json','completion.json','independent_verification.json')]
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel
    assert digest(p['checkpoint']['path'])==p['checkpoint']['sha256']
    assert c['status']==s['status']=='COMPLETE_VERIFIED_DESCRIPTIVE' and v['status']=='PASS'
    assert c['new_model_calls']==s['new_model_calls']==0
    assert c['parameter_updates']==s['parameter_updates']==0
    assert digest(OUT/'summary.json')==c['summary_sha256']
    assert digest(OUT/'physical_brow_windows.npz')==c['windows_sha256']
    assert digest(ROOT/'assets/verify_v5_brow_mean_oracle_derivatives.py')==v['verifier_sha256']
    return p,s,c,v


def draft():
    p,s,c,v=validate();assert not (OUT/'published.json').exists()
    pool=s['pooled'];count=s['paired_counts']
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.8),layout='constrained')
    for label in LABELS:
        x=pool[label]
        axes[0].scatter(x['mean_bias_rms'],x['entry_jerk_error_rms'],color=COLORS[label],s=100,label=NAMES[label])
    axes[0].set(xlabel='Brow mean-bias RMS (lower is better)',
                ylabel='Entry jerk error RMS (lower is better)',
                title='95 windows: bias and entry tradeoff')
    axes[0].legend(loc='upper right',fontsize=8)
    for item in s['by_chain']:
        start=item['chain_start']
        a=item['conditions']['baseline'];b=item['conditions']['brow_mean_gt']
        axes[1].annotate('',xy=(b['mean_bias_rms'],b['entry_jerk_error_rms']),
            xytext=(a['mean_bias_rms'],a['entry_jerk_error_rms']),
            arrowprops={'arrowstyle':'->','lw':1.7,'color':'#64748b'})
        axes[1].scatter([a['mean_bias_rms']],[a['entry_jerk_error_rms']],color='#64748b',s=60)
        axes[1].scatter([b['mean_bias_rms']],[b['entry_jerk_error_rms']],color='#2563eb',s=60)
        axes[1].annotate(str(start),(b['mean_bias_rms'],b['entry_jerk_error_rms']),
                         xytext=(4,3),textcoords='offset points',fontsize=8)
    axes[1].set(xlabel='Per-chain mean-bias RMS',ylabel='Per-chain entry jerk error RMS',
                title='Archived history → GT-mean history')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(OUT/'oracle_mean_jerk_tradeoff.png',dpi=170);plt.close(fig)
    rows=[]
    for label in LABELS:
        x=pool[label]
        rows.append(f"| {NAMES[label]} | {x['commit_rmse']:.4f} | {x['mean_bias_rms']:.4f} | {x['centered_error_rms']:.4f} | {x['entry_jerk_pred_gt_ratio']:.3f} | {x['entry_jerk_error_rms']:.4f} | {x['interior_jerk_pred_gt_ratio']:.3f} | {x['interior_jerk_error_rms']:.4f} | {x['within_window_amplitude_ratio']:.3f} |")
    chains=[]
    for item in s['by_chain']:
        for label in LABELS:
            x=item['conditions'][label]
            chains.append(f"| {item['chain_start']} | {NAMES[label]} | {x['mean_bias_rms']:.3f} | {x['entry_jerk_error_rms']:.3f} | {x['interior_jerk_error_rms']:.3f} | {x['within_window_amplitude_ratio']:.3f} |")
    entry_change=(pool['brow_mean_gt']['entry_jerk_error_rms']/pool['baseline']['entry_jerk_error_rms']-1)*100
    interior_change=(pool['brow_mean_gt']['interior_jerk_error_rms']/pool['baseline']['interior_jerk_error_rms']-1)*100
    md=f'''# R-2026-09-25-109：95窗GT眉毛历史均值干预的导数复核

关联 **E-111**，承接[E-098只改眉毛历史均值](2026-09-25-v5-brow-history-mean-intervention.md)与[E-110偏差/jerk分项核验](2026-09-25-v5-brow-bias-jerk-separation.md)。只读E-097/E-098已归档的五条已见验证链、各19个有历史窗口：原自身历史、仅把眉毛历史均值平移到GT、完整GT眉毛历史，三条件各95窗。复用当时同检查点/随机流的原始输出，没有新模型推理、训练或参数修改。每窗仍独立使用原归档上一窗历史，不把干预输出滚动到下一窗。

## 主要结果

E-098的“只改GT历史均值使眉毛提交RMSE**{pool['baseline']['commit_rmse']:.4f}→{pool['brow_mean_gt']['commit_rmse']:.4f}**”得以原始数组复现；但同一95窗的**接缝匹配三阶差分误差RMS由{pool['baseline']['entry_jerk_error_rms']:.4f}增到{pool['brow_mean_gt']['entry_jerk_error_rms']:.4f}（+{entry_change:.1f}%）**，95窗仅**{count['brow_mean_gt']['entry_jerk_error_rms_better_than_baseline']}/95**接缝误差更低。段内匹配jerk误差**{pool['baseline']['interior_jerk_error_rms']:.4f}→{pool['brow_mean_gt']['interior_jerk_error_rms']:.4f}（+{interior_change:.1f}%）**，仅**{count['brow_mean_gt']['interior_jerk_error_rms_better_than_baseline']}/95**更低。于是“总RMSE明显下降”不能当“抖动下降”。

完整GT眉毛历史条件的接缝导数误差为**{pool['brow_gt']['entry_jerk_error_rms']:.4f}**，低于原历史；说明单独替换均值与保留真实历史形状不等价。不过其段内误差为**{pool['brow_gt']['interior_jerk_error_rms']:.4f}**，并未证明全部时序问题解决。GT均值单独在95窗中**{count['brow_mean_gt']['mean_bias_rms_better_than_baseline']}/95**偏差较低，却仅**{count['brow_mean_gt']['all_five_brow_better_than_baseline']}/95**同时在预列的眉毛偏差、去均值误差、接缝与段内导数误差及幅度相对原历史更好。该计数是描述性相对比较，不是绝对质量通过率。

| 条件 | 提交RMSE | 均值偏差RMS | 去均值误差RMS | 接缝jerk/GT | 接缝jerk误差RMS | 段内jerk/GT | 段内jerk误差RMS | 窗内幅度/GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![95窗均值偏差与接缝导数误差的权衡](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/oracle_mean_jerk_tradeoff.png)

## 链间差异与证据边界

| 链起点 | 条件 | 均值偏差RMS | 接缝jerk误差RMS | 段内jerk误差RMS | 窗内幅度/GT |
|---:|---|---:|---:|---:|---:|
{chr(10).join(chains)}

链0的幅度/GT在三条件下约0.65–0.76，链3000却约2.22–2.73；合并幅度接近1无法代表每条链。1000和3000的均值偏差改善明显，但接缝误差分别上升。2000链的均值偏差在本轮按**逐窗偏差RMS**汇总后甚至略增；这与E-098按整链误差分解报告的整体眉毛RMSE略降使用不同统计单位，不是原数字互相矛盾。

三阶后向差分沿用E-103：新提交端点20–22为接缝，23–29为完全生成的段内。导数误差与相同真实帧逐值相减后再求RMS，不把预测/GT导数幅值倍率近1当作时序匹配。输入历史的均值平移使用推理时不可获得的GT，且E-098已发现部分眉毛输入越过本批真实系数范围；本轮的接缝是**每个独立反事实窗口对自身前缀的条件兼容性**，不等于已部署的连续动画接缝。五条链先前已被检查，不是新的独立确认集；95个重叠窗口也不视为95个独立人物。

E-110在四条train链/16个随机历史对照上发现均值与接缝误差权衡，本轮在不同的五条已见验证链/95个GT均值条件上复核同一**方向**，但二者改变历史的方式不同，不能合并成同一个因果效应或人口统计估计。独立脚本从原输出逐链、逐窗重算全部指标与计数，和E-098原眉毛RMSE逐值一致；解析阶跃支持核验通过，69项源码和输入哈希完整，零新模型调用/更新。

## 决策

关闭“把生成眉毛历史均值直接校正到GT就能同时减抖”的推断：它依赖不可用的GT均值，且这两批局部对照均表明偏差收益可伴随接缝代价。接下来只考虑**可在推理时取得的慢基线状态**，并在任何训练前先审计它的目标可识别性、跨窗连续性以及与未来真实动作的兼容性；E-106的硬回接目标已失败，不重跑同类短训。仍未证明流匹配原理本身错误，也未得到满足偏差、jerk、幅度、全身保真的修复模型。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/protocol.json) / [完整逐窗指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/summary.json)
- [物理眉毛窗口](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/physical_brow_windows.npz) / [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/independent_verification.json)
- [本轮分析脚本](../../assets/analyze_v5_brow_mean_oracle_derivatives.py) / [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_mean_oracle_derivatives_v1/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_mean_oracle_derivatives.py)
'''
    RECORD.write_text(md,encoding='utf-8')
    print('E111 draft and chart ready')


def finalize():
    p,s,c,v=validate();assert RECORD.exists() and read(OUT/'visual_review.json')['status']=='PASS'
    assert not (OUT/'published.json').exists()
    line='> **E-111完成：95窗眉毛均值神谕的减抖反证**。只读E-098既有五链95窗：GT历史均值使眉毛RMSE0.2580→0.1469，但接缝匹配jerk误差0.0811→0.0992，仅31/95窗降低；段内误差亦略增。完整GT眉毛历史接缝误差0.0622，说明均值校正和形状条件不同。69源码/逐窗独立重算通过，零新推理/更新；不把偏差下降误报成减抖。见[完整记录](paper-workbench/records/'+RECORD.name+')。\n\n'
    path=ROOT/'PROGRESS.md';txt=path.read_text(encoding='utf-8');assert '**E-111完成' not in txt
    at=txt.index('\n\n')+2;path.write_text(txt[:at]+line+txt[at:],encoding='utf-8')
    path=ROOT/'paper-workbench/tasks.md';txt=path.read_text(encoding='utf-8');assert '**E-111完成' not in txt
    marker='## 进行中 / 下一步\n\n';assert marker in txt
    txt=txt.replace(marker,marker+line.replace('paper-workbench/records/','records/'),1)
    txt=txt.replace('## 已完成\n\n','## 已完成\n\n- [x] E-111只读复核既有95窗GT均值干预：偏差下降而接缝导数误差上升；逐窗独立重算、零新推理/更新。[记录](records/'+RECORD.name+')。\n',1)
    path.write_text(txt,encoding='utf-8')
    for path,marker,row in [
        (ROOT/'paper-workbench/experiments.md','|---|---|---|---|---|---|---|\n',
         f'| E-111 | 95窗GT眉毛均值干预的导数复核 | 复用E-097/E-098五条已见验证链各19窗、三条件，零新推理 | 眉毛RMSE0.2580→0.1469，接缝匹配jerk误差0.0811→0.0992；仅31/95窗接缝改善 | [逐窗指标与核验](records/{RECORD.name}) | GT均值不可推理获取，独立窗口非闭环；不能将RMSE改善称为减抖 | **完成；零更新** |\n'),
        (ROOT/'paper-workbench/records/README.md','|---|---|---|---|---|\n',
         f'| R-2026-09-25-109 | 2026-09-25 | [95窗眉毛均值干预的接缝/段内导数复核]({RECORD.name}) | E-111、E-098、E-110、继续授权 | GT均值神谕降低RMSE但接缝误差增加；69源码/逐窗独立核验、零新推理/更新 |\n')]:
        txt=path.read_text(encoding='utf-8');assert marker in txt and row not in txt
        path.write_text(txt.replace(marker,marker+row,1),encoding='utf-8')
    write('published.json',{'status':'PUBLISHED_VERIFIED_DESCRIPTIVE',
        'time':time.strftime('%Y-%m-%d %H:%M:%S'),'source_count':len(p['source_hashes']),
        'record_sha256':digest(RECORD),'plot_sha256':digest(OUT/'oracle_mean_jerk_tradeoff.png'),
        'summary_sha256':digest(OUT/'summary.json')})
    print('E111 workbench published')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('draft','finalize'))
    {'draft':draft,'finalize':finalize}[parser.parse_args().action]()
