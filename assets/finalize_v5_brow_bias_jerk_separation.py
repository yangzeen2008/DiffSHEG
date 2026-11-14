# -*- coding: utf-8 -*-
"""Publish E110's archived-output bias/jerk tradeoff audit."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2'
FAILED = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v1'
RECORD = ROOT/'paper-workbench/records/2026-09-25-v5-brow-bias-jerk-separation.md'
LABELS = ('baseline', 'mean_only', 'shape_only', 'full_brow')
NAMES = {'baseline': 'Reference seed', 'mean_only': 'History mean only',
         'shape_only': 'Centered shape only', 'full_brow': 'Entire brow history'}
COLORS = {'baseline': '#64748b', 'mean_only': '#2563eb',
          'shape_only': '#e49b22', 'full_brow': '#0e9e75'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def validate():
    p, s, c, v = [read(OUT/name) for name in
        ('protocol.json', 'summary.json', 'completion.json', 'independent_verification.json')]
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    assert c['status'] == s['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    assert v['status'] == 'PASS' and v['entry_interior_support_analytic'] is True
    assert c['new_model_calls'] == s['new_model_calls'] == 0
    assert c['parameter_updates'] == s['parameter_updates'] == 0
    assert digest(OUT/'summary.json') == c['summary_sha256']
    assert digest(OUT/'physical_brow_windows.npz') == c['windows_sha256']
    assert digest(ROOT/'assets/verify_v5_brow_bias_jerk_separation.py') == v['verifier_sha256']
    assert read(FAILED/'failure.json')['status'] == 'STOPPED_BEFORE_METRICS'
    return p, s, c, v


def draft():
    p, s, c, v = validate()
    assert not (OUT/'published.json').exists()
    pool = s['pooled']
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout='constrained')
    for label in LABELS:
        row = pool[label]
        axes[0].scatter(row['mean_bias_rms'], row['entry_jerk_error_rms'],
                        color=COLORS[label], s=95, label=NAMES[label])
        axes[1].scatter(row['within_window_amplitude_ratio'], row['interior_jerk_error_rms'],
                        color=COLORS[label], s=95, label=NAMES[label])
    axes[0].set(xlabel='Mean brow bias RMS (lower is better)',
                ylabel='Entry jerk error RMS (lower is better)',
                title='Bias versus boundary compatibility')
    axes[1].axvline(1, color='#777', ls='--', lw=1)
    axes[1].set(xlabel='Within-window brow amplitude / GT (1 = matched size)',
                ylabel='Interior jerk error RMS (lower is better)',
                title='Amplitude versus interior derivative error')
    for ax in axes: ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, loc='upper right')
    fig.savefig(OUT/'bias_jerk_tradeoff.png', dpi=170); plt.close(fig)
    table = []
    for label in LABELS:
        x = pool[label]
        table.append(f"| {NAMES[label]} | {x['mean_bias_rms']:.3f} | {x['centered_error_rms']:.3f} | {x['entry_jerk_pred_gt_ratio']:.3f} | {x['entry_jerk_error_rms']:.3f} | {x['interior_jerk_pred_gt_ratio']:.3f} | {x['interior_jerk_error_rms']:.3f} | {x['within_window_amplitude_ratio']:.3f} | {x['nonbrow187_normalized_rmse']:.3f} |")
    chains = []
    for chain in s['by_chain']:
        start = chain['chain_start']
        for label in LABELS:
            x = chain['conditions'][label]
            chains.append(f"| {start} | {NAMES[label]} | {x['mean_bias_rms']:.3f} | {x['entry_jerk_pred_gt_ratio']:.2f} | {x['interior_jerk_pred_gt_ratio']:.2f} | {x['within_window_amplitude_ratio']:.2f} |")
    count = s['paired_counts_vs_full_brow']
    md = f'''# R-2026-09-25-108：眉毛偏差、接缝与段内jerk分项核验

关联 **E-110**，承接[E-109眉毛历史均值/形状拆分](2026-09-25-v5-brow-history-mean-shape.md)及[E-103真实输出抖动位置](2026-09-25-v5-brow-jitter-locations.md)。本轮只读E-109/E-108已归档的四种第二窗条件：参照原输出、仅换历史均值、仅换去均值形状、完整换眉毛历史。四条已见train链×四个替代种子，第二窗固定噪声；无新模型调用或更新。参照输出在四种子下只是重复的对照，不能当作四次独立采样。

## 结论：偏差与高阶突变不能用同一个数验收

合并16个成对条件，历史**均值单独**使眉毛提交均值偏差RMS从参照**{pool['baseline']['mean_bias_rms']:.3f}**移到**{pool['mean_only']['mean_bias_rms']:.3f}**，但接缝三阶差分对同帧GT的误差RMS从**{pool['baseline']['entry_jerk_error_rms']:.3f}**升到**{pool['mean_only']['entry_jerk_error_rms']:.3f}**。完整眉毛替换偏差更低（**{pool['full_brow']['mean_bias_rms']:.3f}**），接缝导数误差仍为**{pool['full_brow']['entry_jerk_error_rms']:.3f}**。去均值形状单独使接缝导数误差降至**{pool['shape_only']['entry_jerk_error_rms']:.3f}**，但偏差仍为**{pool['shape_only']['mean_bias_rms']:.3f}**、窗内幅度只有GT的**{pool['shape_only']['within_window_amplitude_ratio']:.3f}**。这些是局部反事实结果，不能把任何一组当作真实长链修复。

参照输出段内jerk幅值是GT的**{pool['baseline']['interior_jerk_pred_gt_ratio']:.3f}倍**，看起来接近1，其逐帧匹配的导数误差RMS却为**{pool['baseline']['interior_jerk_error_rms']:.3f}**；幅值相近不等于时间、方向和形状正确。四条件窗内幅度/GT为**{pool['baseline']['within_window_amplitude_ratio']:.3f}、{pool['mean_only']['within_window_amplitude_ratio']:.3f}、{pool['shape_only']['within_window_amplitude_ratio']:.3f}、{pool['full_brow']['within_window_amplitude_ratio']:.3f}**，合并后均明显不足。这里的幅度比按16个条件窗口各自去均值后统一求RMS，不以链间慢漂移冒充局部运动。

| 条件 | 均值偏差RMS | 去均值误差RMS | 接缝jerk/GT | 接缝jerk误差RMS | 段内jerk/GT | 段内jerk误差RMS | 窗内幅度/GT | 非眉毛187维归一化RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

![眉毛均值偏差、接缝误差及段内幅度的权衡](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/bias_jerk_tradeoff.png)

相对完整眉毛历史条件，均值单独在16例中只有**{count['mean_only']['mean_bias_rms']}/16**例的均值偏差更低、**{count['mean_only']['entry_jerk_error_rms']}/16**例接缝导数误差更低、**{count['mean_only']['interior_jerk_error_rms']}/16**例段内导数误差更低；在本轮五项眉毛相对比较中同时较好的为**{count['mean_only']['all_brow_five_better']}/16**。形状单独的接缝/段内误差较低分别为**{count['shape_only']['entry_jerk_error_rms']}/16**和**{count['shape_only']['interior_jerk_error_rms']}/16**，但它的平均偏差和幅度不理想。这些计数只是相对归档对照，不是预注册的绝对过线数。

## 链间差异与测量边界

| 链起点 | 条件 | 均值偏差RMS | 接缝jerk/GT | 段内jerk/GT | 窗内幅度/GT |
|---:|---|---:|---:|---:|---:|
{chr(10).join(chains)}

例如22100链仅换均值时，偏差从参照**{s['by_chain'][2]['conditions']['baseline']['mean_bias_rms']:.3f}**降到**{s['by_chain'][2]['conditions']['mean_only']['mean_bias_rms']:.3f}**，接缝jerk倍率却从**{s['by_chain'][2]['conditions']['baseline']['entry_jerk_pred_gt_ratio']:.2f}**升到**{s['by_chain'][2]['conditions']['mean_only']['entry_jerk_pred_gt_ratio']:.2f}**；6100链换均值反而让偏差从**{s['by_chain'][0]['conditions']['baseline']['mean_bias_rms']:.3f}**增到**{s['by_chain'][0]['conditions']['mean_only']['mean_bias_rms']:.3f}**。合并改善不代表每条链都可校正。

三阶后向差分沿用E-103同一索引：提交端点20–22为接缝，涉及历史与新输出；23–29完全在新输出内部。独立解析阶跃测试和逐数组重算通过。**均值/形状两组前缀是人为构造的历史**，所以这里的接缝指标只能叫该条件下的边界兼容性，不能当已部署连续动画的接缝质量。非眉毛187维归一化RMSE仅作交叉通道保真监视，也不替代物理动作与视觉审查。

首次冻结的`v1`在逐样本计算前因过严的数组形状断言停止，保留[失败记录](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v1/failure.json)；`v2`仅放宽对批量/单样本共同适用的断言，在新目录完整重算，未改输入或指标定义。81项源码及输入哈希、全192维参照、物理眉毛数组和逐样本指标由独立脚本核验通过；零新推理、零参数更新。

## 决策

当前证据不支持“纠正眉毛均值即可减抖”，也不支持只压低jerk幅值：必须分别验收均值保真、去均值误差、接缝与段内匹配导数误差、窗内幅度，并继续守住其他通道保真。下一项先对可学习的慢基线状态/目标做**连续性与可行性预检**，同时与E-106已失败的直接回接目标区分；预检通过前不训练，不读取预留确认链。四条已见训练链的一窗局部干预无法证明流匹配原理本身错误或模型在留出数据上的泛化表现。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/protocol.json) / [逐条件逐链指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/summary.json)
- [物理眉毛数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/physical_brow_windows.npz) / [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/independent_verification.json)
- [分析脚本](../../assets/analyze_v5_brow_bias_jerk_separation_v2.py) / [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_bias_jerk_separation_v2/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_bias_jerk_separation.py)
'''
    RECORD.write_text(md, encoding='utf-8')
    print('E110 draft and chart ready')


def finalize():
    p, s, c, v = validate()
    assert RECORD.exists() and read(OUT/'visual_review.json')['status'] == 'PASS'
    assert not (OUT/'published.json').exists()
    line = '> **E-110完成：眉毛偏差与接缝/段内抖动必须分项验收**。只读16组固定第二窗：仅换历史均值使合并偏差RMS0.245→0.206，但接缝匹配jerk误差0.083→0.130；仅换形状接缝误差0.060，偏差仍0.238且窗内幅度0.429×GT。参照段内jerk幅值0.981×GT仍有匹配导数误差；不以倍率近1放行。v1断言中止保留、v2独立重算，零模型调用/更新。见[完整记录](paper-workbench/records/'+RECORD.name+')。\n\n'
    path = ROOT/'PROGRESS.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-110完成' not in txt
    at = txt.index('\n\n')+2
    path.write_text(txt[:at]+line+txt[at:], encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-110完成' not in txt
    marker = '## 进行中 / 下一步\n\n'; assert marker in txt
    txt = txt.replace(marker, marker+line.replace('paper-workbench/records/', 'records/'), 1)
    txt = txt.replace('## 已完成\n\n', '## 已完成\n\n- [x] E-110只读分项核验眉毛偏差、接缝/段内导数误差与幅度；v1形状断言停止保留、v2独立重算，零模型调用/更新。[记录](records/'+RECORD.name+')。\n', 1)
    path.write_text(txt, encoding='utf-8')
    for path, marker, row in [
        (ROOT/'paper-workbench/experiments.md', '|---|---|---|---|---|---|---|\n',
         f'| E-110 | 偏差、接缝/段内jerk与幅度分项验收 | 复用E-109/E-108四链×四种子第二窗，无新推理；E-103三阶差分位置 | 历史均值使合并偏差0.245→0.206、接缝误差0.083→0.130；形状使接缝误差0.060但幅度0.429×GT | [逐链结果及边界](records/{RECORD.name}) | 人工历史的一窗边界兼容性，非闭环修复；倍率近1不能替代导数匹配误差 | **完成；零更新** |\n'),
        (ROOT/'paper-workbench/records/README.md', '|---|---|---|---|---|\n',
         f'| R-2026-09-25-108 | 2026-09-25 | [眉毛偏差与接缝/段内jerk分项核验]({RECORD.name}) | E-110、E-109、E-103、继续授权 | 均值/形状存在偏差-导数-幅度权衡；v1中止保留、v2独立核验，零新推理/更新 |\n')]:
        txt = path.read_text(encoding='utf-8')
        assert marker in txt and row not in txt
        path.write_text(txt.replace(marker, marker+row, 1), encoding='utf-8')
    write('published.json', {'status': 'PUBLISHED_VERIFIED_DESCRIPTIVE',
        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'source_count': len(p['source_hashes']),
        'record_sha256': digest(RECORD), 'plot_sha256': digest(OUT/'bias_jerk_tradeoff.png'),
        'summary_sha256': digest(OUT/'summary.json')})
    print('E110 workbench published')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('draft', 'finalize'))
    actions = {'draft': draft, 'finalize': finalize}
    actions[parser.parse_args().action]()
