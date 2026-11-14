# -*- coding: utf-8 -*-
"""Publish E109 mean/shape local history response with fidelity boundaries."""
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
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1'
RECORD = ROOT/'paper-workbench/records/2026-09-25-v5-brow-history-mean-shape.md'
STARTS = (6100, 14100, 22100, 35100)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def validate():
    p, s, c, v, run = [read(OUT/name) for name in
        ('protocol.json', 'summary.json', 'completion.json', 'independent_verification.json', 'run.json')]
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    assert c['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE' and v['status'] == 'PASS'
    assert run['status'] == 'COMPLETE_PENDING_ANALYSIS' and run['model_unchanged'] is True
    assert c['parameter_updates'] == run['parameter_updates'] == 0
    assert v['baseline_192d_replay_max_abs_normalized_diff'] == 0
    assert v['all_187_nonbrow_history_dimensions_fixed_exact'] is True
    assert digest(OUT/'summary.json') == c['summary_sha256']
    assert digest(OUT/'effect_arrays.npz') == c['effects_sha256']
    assert digest(ROOT/'assets/verify_v5_brow_history_mean_shape.py') == v['verifier_sha256']
    return p, s, c, v, run


def draft():
    p, s, c, v, run = validate()
    assert not (OUT/'published.json').exists()
    effects = np.load(OUT/'effect_arrays.npz', allow_pickle=False)
    categories = ('mean_only', 'shape_only', 'full_brow')
    names = ('Mean change only', 'Centered shape only', 'Entire brow change')
    colors = ('#2563eb', '#e49b22', '#0e9e75')
    per_chain = []
    for ci, start in enumerate(STARTS):
        per_chain.append({'chain_start': start,
            **{name+'_output_shift_rms': rms(effects[name][:, ci]) for name in categories},
            **{name+'_mean_shift_rms': rms(effects[name][:, ci].mean(axis=1)) for name in categories}})
    loo = []
    for drop, start in enumerate(STARTS):
        keep = [i for i in range(4) if i != drop]
        mean = effects['mean_only'][:, keep].mean(axis=2).reshape(-1)
        full = effects['full_brow'][:, keep].mean(axis=2).reshape(-1)
        loo.append({'dropped_chain': start,
            'mean_shift_projection': float(np.dot(mean, full)/np.dot(full, full)),
            'mean_shift_cosine': float(np.dot(mean, full)/(np.linalg.norm(mean)*np.linalg.norm(full)))})
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(7.8, 5.2), layout='constrained')
    for index, (name, label, color) in enumerate(zip(categories, names, colors)):
        values = [row[name+'_output_shift_rms'] for row in per_chain]
        ax.bar(x+(index-1)*.24, values, width=.22, label=label, color=color)
    ax.set(xticks=x, xticklabels=[str(start) for start in STARTS],
           xlabel='Known training chain start',
           ylabel='RMS of next-window brow output change',
           title='E109: different brow-history components have different effects')
    ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=9)
    fig.savefig(OUT/'mean_shape_by_chain.png', dpi=170); plt.close(fig)
    table = []
    for row in per_chain:
        table.append(f"| {row['chain_start']} | {row['mean_only_output_shift_rms']:.3f} | {row['shape_only_output_shift_rms']:.3f} | {row['full_brow_output_shift_rms']:.3f} | {row['mean_only_mean_shift_rms']:.3f} | {row['shape_only_mean_shift_rms']:.3f} |")
    paired = []
    for start in STARTS:
        for row in (x for x in s['paired_rows'] if x['chain_start'] == start):
            paired.append(f"| {start} | {row['seed']} | {row['input_mean_delta_rms']:.3f} | {row['input_shape_delta_rms']:.3f} | {row['mean_only']['mean_shift_rms']:.3f} | {row['shape_only']['mean_shift_rms']:.3f} | {row['mean_only']['commit_rmse']:.3f} | {row['shape_only']['commit_rmse']:.3f} | {row['full_brow']['commit_rmse']:.3f} |")
    count = lambda cond, metric: sum(cond(row[metric], row['full_brow']) for row in s['paired_rows'])
    mean_rmse_better = count(lambda a,b:a['commit_rmse']<b['commit_rmse'], 'mean_only')
    mean_jerk_closer = count(lambda a,b:abs(a['interior_jerk_ratio_to_gt']-1)<abs(b['interior_jerk_ratio_to_gt']-1), 'mean_only')
    mean_amplitude_closer = count(lambda a,b:abs(a['amplitude_ratio_to_gt']-1)<abs(b['amplitude_ratio_to_gt']-1), 'mean_only')
    shape_jerk_closer = count(lambda a,b:abs(a['interior_jerk_ratio_to_gt']-1)<abs(b['interior_jerk_ratio_to_gt']-1), 'shape_only')
    shape_amplitude_closer = count(lambda a,b:abs(a['amplitude_ratio_to_gt']-1)<abs(b['amplitude_ratio_to_gt']-1), 'shape_only')
    pool = s['pooled']; remainder = pool['nonlinear_remainder']
    md = f'''# R-2026-09-25-107：眉毛历史均值与去均值形状的次窗响应

关联 **E-109**，承接[E-108眉毛五维局部历史隔离](2026-09-25-v5-brow-history-seed-isolation.md)。继续使用相同E14原模型、四条已见train链、五个首窗种子及固定第二窗噪声`100926`。以参照种子`100925`的20帧眉毛历史为基准，另外四种子的历史差异`Δ`拆成20帧平均差`mean(Δ)`和去均值的`Δ−mean(Δ)`。分别只输入这两部分；其余187维历史、音频、说话人、GT不变。E-108原完整眉毛替换输出作为对照。一批原始第二窗回放，加八批新推理；零参数更新。

## 结果与解释

四链×四种子合并，**均值部分单独输入**导致的下一窗眉毛提交变化RMS为**{pool['mean_only']['output_shift_rms']:.4f}**，完整眉毛差异为**{pool['full_brow']['output_shift_rms']:.4f}**；**形状部分单独输入**为**{pool['shape_only']['output_shift_rms']:.4f}**。按提交10帧的眉毛均值向量，均值部分与完整替换的投影系数**{pool['mean_only']['mean_shift_projection_on_full']:.3f}**、余弦**{pool['mean_only']['mean_shift_cosine_with_full']:.3f}**；形状部分分别为**{pool['shape_only']['mean_shift_projection_on_full']:.3f}**、**{pool['shape_only']['mean_shift_cosine_with_full']:.3f}**。这说明本批次**大部分可复现的整窗偏置方向由历史均值驱动**；投影系数不是因果占比，也不是抖动改善率。

模型并非严格线性：完整眉毛效应减去均值效应与形状效应后的余项RMS为**{remainder['output_shift_rms']:.4f}**，相对完整眉毛效应RMS为**{remainder['relative_to_full_output_shift']*100:.1f}%**。逐链差异也明显：14100链形状单独效应RMS **{per_chain[1]['shape_only_output_shift_rms']:.3f}**，与其均值单独效应 **{per_chain[1]['mean_only_output_shift_rms']:.3f}** 相当。逐一去掉任意一链后，均值效应与完整替换的方向余弦为**{min(row['mean_shift_cosine'] for row in loo):.3f}–{max(row['mean_shift_cosine'] for row in loo):.3f}**；合并结论不应代替每链判断。

| 链起点 | 均值单独输出变化RMS | 形状单独输出变化RMS | 完整眉毛变化RMS | 均值单独的整窗均值变化RMS | 形状单独的整窗均值变化RMS |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

![四条链的均值、形状与完整眉毛历史效应](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/mean_shape_by_chain.png)

本轮没有找到可放行的减抖方法。16个非参照配对中，均值单独相对完整眉毛替换只有**{mean_rmse_better}/16**个眉毛RMSE较低、**{mean_jerk_closer}/16**个段内jerk更接近GT、**{mean_amplitude_closer}/16**个窗内幅度更接近GT；形状单独在jerk/幅度上分别是**{shape_jerk_closer}/16**和**{shape_amplitude_closer}/16**。16例合并提交眉毛RMSE依次为均值单独**{pool['mean_only']['commit_rmse']:.4f}**、形状单独**{pool['shape_only']['commit_rmse']:.4f}**、完整眉毛替换**{pool['full_brow']['commit_rmse']:.4f}**。这不是独立自然度评估，且该比较的完整眉毛替换仍是偏差很大的原模型输出。

| 链起点 | 种子 | 输入均值差RMS | 输入形状差RMS | 均值组输出均值变化RMS | 形状组输出均值变化RMS | 均值组提交RMSE | 形状组提交RMSE | 完整组提交RMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(paired)}

## 核验和下一步

- 参照第二窗192维逐值回放；各组已知历史的其他187维逐值固定。两部分输入代数和对原眉毛差异的最大归一化误差**{v['mean_plus_shape_input_max_algebra_error_normalized']:.2e}**，形状组在FP32实际输入中的最大时间均值残差**{v['shape_only_realized_time_mean_max_abs_normalized']:.2e}**，远低于实际输入差。全部输出、指标和余项由独立脚本重算，80项源码及输入哈希、检查点哈希通过。
- 仅固定一个非眉毛历史基准及第二窗；干预输出未继续滚动。四条已见训练链与四种子不能证明其他人物、留出链或长期轨迹具有相同比例。输入拆分是代数上的，输出响应仍可非线性且跨通道。
- 下一项应把**基线偏差**与**高频/接缝抖动**分成不同准入指标，再对历史均值条件做可学习且保幅度的目标/约束审计；在目标可行性与已知门槛未核对前，不启动正式训练或把固定偏置校正当模型改进。

本轮九次批采样耗时{run['wall_seconds']:.1f}秒、CUDA分配峰值{run['peak_allocated_mib']:.1f}MiB，低于180秒/2048MiB上限；模型参数哈希未变。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/protocol.json) / [拆分输入历史](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/histories.npy)
- [原始输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/outputs.npy) / [逐链指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/summary.json) / [效应数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/effect_arrays.npz)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/independent_verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/completion.json)
- [采样/分析脚本](../../assets/probe_v5_brow_history_mean_shape.py) / [脚本快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_mean_shape_v1/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_history_mean_shape.py)
'''
    RECORD.write_text(md, encoding='utf-8')
    write('derived_metrics.json', {'per_chain': per_chain, 'leave_one_chain_out': loo,
        'mean_only_rmse_better_count_of_16': mean_rmse_better,
        'mean_only_jerk_closer_count_of_16': mean_jerk_closer,
        'mean_only_amplitude_closer_count_of_16': mean_amplitude_closer,
        'shape_only_jerk_closer_count_of_16': shape_jerk_closer,
        'shape_only_amplitude_closer_count_of_16': shape_amplitude_closer,
        'record_sha256': digest(RECORD)})
    print('E109 draft and chart ready')


def finalize():
    p, s, c, v, run = validate()
    assert RECORD.exists() and read(OUT/'visual_review.json')['status'] == 'PASS'
    assert digest(RECORD) == read(OUT/'derived_metrics.json')['record_sha256']
    assert not (OUT/'published.json').exists()
    line = '> **E-109完成：眉毛历史均值/形状拆分**。固定其余187维与第二窗噪声，原输出192维精确回放；均值单独/形状单独/完整眉毛历史变化引起的次窗眉毛变化RMS=0.2365/0.0627/0.2258。均值驱动偏置方向，但存在链间例外；非加性余项RMS为完整响应的18.3%。RMSE、jerk、幅度未同步改善，非减抖修复。8次新推理、1次回放、零更新，80源码与独立重算通过。见[完整记录](paper-workbench/records/'+RECORD.name+')。\n\n'
    path = ROOT/'PROGRESS.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-109完成' not in txt
    at = txt.index('\n\n')+2
    path.write_text(txt[:at]+line+txt[at:], encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-109完成' not in txt
    marker = '## 进行中 / 下一步\n\n'; assert marker in txt
    txt = txt.replace(marker, marker+line.replace('paper-workbench/records/', 'records/'), 1)
    txt = txt.replace('## 已完成\n\n', '## 已完成\n\n- [x] E-109完成四链眉毛历史均值/形状拆分：原输出逐值回放，8批新推理、零更新；独立验证偏置、幅度、jerk及非加性余项。[记录](records/'+RECORD.name+')。\n', 1)
    path.write_text(txt, encoding='utf-8')
    for path, marker, row in [
        (ROOT/'paper-workbench/experiments.md', '|---|---|---|---|---|---|---|\n',
         f'| E-109 | 眉毛历史均值/形状拆分 | 四条已见train链×四替换种子，固定其余187维与第二窗噪声；1回放+8新批采样 | 均值/形状/完整眉毛输出变化RMS0.2365/0.0627/0.2258；非加性余项RMS为完整响应18.3%，14100链形状效应同量级 | [逐链拆分及核验](records/{RECORD.name}) | 主要定位基线传递，非高频减抖/泛化或可放行训练目标 | **完成；零更新** |\n'),
        (ROOT/'paper-workbench/records/README.md', '|---|---|---|---|---|\n',
         f'| R-2026-09-25-107 | 2026-09-25 | [眉毛历史均值与去均值形状次窗响应]({RECORD.name}) | E-109、E-108、继续授权 | 均值单独响应主导合并偏置、仍有链间例外与非线性余项；80源码/独立核验、零更新 |\n')]:
        txt = path.read_text(encoding='utf-8')
        assert marker in txt and row not in txt
        path.write_text(txt.replace(marker, marker+row, 1), encoding='utf-8')
    write('published.json', {'status': 'PUBLISHED_VERIFIED_DESCRIPTIVE',
        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'source_count': len(p['source_hashes']),
        'record_sha256': digest(RECORD), 'plot_sha256': digest(OUT/'mean_shape_by_chain.png'),
        'summary_sha256': digest(OUT/'summary.json')})
    print('E109 workbench published')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('draft', 'finalize'))
    actions = {'draft': draft, 'finalize': finalize}
    actions[parser.parse_args().action]()
