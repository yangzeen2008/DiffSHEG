# -*- coding: utf-8 -*-
"""Publish E108's fixed-window brow-history isolation, without repair claim."""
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
OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1'
RECORD = ROOT/'paper-workbench/records/2026-09-25-v5-brow-history-seed-isolation.md'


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


def validate():
    p, s = read(OUT/'protocol.json'), read(OUT/'summary.json')
    c, v, run = read(OUT/'completion.json'), read(OUT/'independent_verification.json'), read(OUT/'run.json')
    for relative, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT/relative) == expected, relative
    assert digest(p['checkpoint']['path']) == p['checkpoint']['sha256']
    assert c['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE' and v['status'] == 'PASS'
    assert run['model_unchanged'] is True and run['parameter_updates'] == 0
    assert v['all_187_nonbrow_history_dimensions_fixed_exact'] is True
    assert v['baseline_192d_replay_max_abs_normalized_diff'] == 0
    assert digest(OUT/'summary.json') == c['summary_sha256']
    assert digest(OUT/'effect_arrays.npz') == c['effect_arrays_sha256']
    assert digest(ROOT/'assets/verify_v5_brow_history_seed_isolation.py') == v['verifier_sha256']
    return p, s, c, v, run


def draft():
    p, s, c, v, run = validate()
    assert not (OUT/'published.json').exists()
    data = np.load(OUT/'effect_arrays.npz', allow_pickle=False)
    direct, whole = data['direct'], data['full']
    direct_bias, whole_bias = data['direct_bias'], data['full_bias']
    mean_energy = float(np.mean(direct_bias**2)/np.mean(direct**2))
    whole_mean_energy = float(np.mean(whole_bias**2)/np.mean(whole**2))
    assert 0 <= mean_energy <= 1 and 0 <= whole_mean_energy <= 1
    plot = OUT/'brow_effect_alignment.png'
    fig, ax = plt.subplots(figsize=(7.4, 5.5), layout='constrained')
    colors = ['#2563eb', '#e49b22', '#0e9e75', '#9b62d1']
    for ci, start in enumerate((6100, 14100, 22100, 35100)):
        points = [x for x in s['paired_interventions'] if x['chain_start'] == start]
        ax.scatter([x['full_history_mean_bias_shift_rms'] for x in points],
                   [x['brow_only_mean_bias_shift_rms'] for x in points],
                   label=str(start), color=colors[ci], s=70)
    ax.plot([0, .58], [0, .58], ls='--', lw=1, color='#666')
    ax.set(xlim=(0, .58), ylim=(0, .58),
           xlabel='Second-window brow mean shift: entire history changed',
           ylabel='Second-window brow mean shift: brow history only',
           title='E108: local brow-history effect at one fixed nonbrow reference')
    ax.grid(alpha=.2); ax.legend(title='Known train chain start', fontsize=9)
    fig.savefig(plot, dpi=170); plt.close(fig)
    rows = []
    for start in (6100, 14100, 22100, 35100):
        for item in (x for x in s['paired_interventions'] if x['chain_start'] == start):
            sample = next(x for x in s['sample_rows'] if x['seed'] == item['seed'] and x['chain_start'] == start)
            rows.append(f"| {start} | {item['seed']} | {item['brow_only_mean_bias_shift_rms']:.3f} | {item['full_history_mean_bias_shift_rms']:.3f} | {item['bias_shift_cosine_with_full']:.3f} | {sample['brow_only']['commit_rmse']:.3f} | {sample['brow_only']['within_window_amplitude_ratio']:.2f} | {sample['brow_only']['interior_jerk_ratio']:.2f} |")
    pool = s['pooled']
    md = f'''# R-2026-09-25-106：固定其余历史后眉毛五维的次窗传递

关联 **E-108**，承接[E-107五种子两窗对照](2026-09-25-v5-brow-initial-seed-transfer.md)。本轮沿用E-107已生成的四条已知train链、五个固定首窗种子及E14原模型。第二窗统一采用`100925`首窗的20帧历史作为参照，只把眉毛五维（归一化列141–145）换成另外四种子的对应20帧；其余187维历史、第二窗种子`100926`、音频、说话人和GT均固定。五次batch4推理中一次原样回放、四次新局部干预；无参数更新或后处理。

## 结论

固定其他历史后，仅眉毛五维的改变就使下一窗眉毛输出产生与原E-107整段历史改变**高度同向、量级接近**的变化。四链×四非参照种子合并，提交10帧眉毛变化RMS为**{pool['brow_only_output_shift_rms']:.4f}**，整段历史变化对照为**{pool['full_history_output_shift_rms']:.4f}**；按每窗眉毛均值算，两者为**{pool['brow_only_mean_bias_shift_rms']:.4f}**和**{pool['full_history_mean_bias_shift_rms']:.4f}**。局部变化对整段历史变化的均值向量投影系数为**{pool['bias_shift_projection_on_full']:.3f}**、方向余弦**{pool['bias_shift_cosine_with_full']:.3f}**。这是固定非眉毛历史下的局部响应，不是“眉毛贡献{pool['bias_shift_projection_on_full']*100:.1f}%”的因果分摊；交互项和其他历史单独作用尚未估计。

局部干预导致的眉毛输出变化里，按提交10帧分解，**{mean_energy*100:.2f}%的平方能量是整窗均值移动**，整段历史变化对照为{whole_mean_energy*100:.2f}%。因此这一组结果首先定位的是**眉毛基线/偏置的历史传递**，不能据此称段内高频抖动或接缝jerk已解决。输入只换五维，输出其他187维也发生归一化RMS **{pool['brow_only_nonbrow_normalized_shift_rms']:.4f}** 的变化，说明运行时具有跨通道响应。

眉毛提交RMSE在五种子×四链合并为局部干预**{pool['brow_only_commit_rmse']:.4f}**、原整段历史**{pool['full_history_commit_rmse']:.4f}**，但这只是两组非修复输出的比较。16个非参照配对中，局部干预相对整段历史分别有**10/16**个眉毛RMSE较低、**9/16**个段内jerk更接近GT、**9/16**个窗内幅度更接近GT；三项并不同向，也无预注册修复门槛通过证明，不能选有利种子当成果。

![眉毛单独历史改变与整段历史改变的次窗响应](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/brow_effect_alignment.png)

| 链起点 | 种子 | 局部均值变化RMS | 整段均值变化RMS | 变化方向余弦 | 局部提交RMSE | 局部幅度/GT | 局部段内jerk/GT |
|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## 可复查的边界与下一步

- 独立脚本确认：原参照第二窗192维最大逐值差为0；历史非眉毛187维在所有干预中逐值固定，眉毛五维逐值来自各指定首窗。结果和指标独立重算，79项源码及输入哈希与检查点哈希通过。
- 每个输出只比较新提交20–29帧物理眉毛；没有把已知前缀、未来四帧或经过平滑的输出充作结果。单步干预输出不再继续滚动；四条已见训练链不提供独立泛化、长期稳定性或主观自然度证据。
- 下一项宜在相同四链/五种子/第二窗噪声条件下，把眉毛历史差异分成**整窗均值**与**去均值变化形状**分别输入，检查偏置与jerk/幅度是否由不同信息驱动；同时保留其他通道保真门槛。该实验尚未执行。本轮仍不启动正式训练、不修改默认模型。

五次采样用时{run['wall_seconds']:.1f}秒，CUDA分配峰值{run['peak_allocated_mib']:.1f}MiB，低于180秒/2048MiB上限；终态模型哈希未变。

- [冻结协议](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/protocol.json) / [上下文输入](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/contexts.npy)
- [原始输出](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/outputs.npy) / [逐配对指标](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/summary.json) / [效应数组](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/effect_arrays.npz)
- [独立核验](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/independent_verification.json) / [完成回执](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/completion.json)
- [采样分析脚本](../../assets/probe_v5_brow_history_seed_isolation.py) / [源码快照](../../bvh_output/root_motion_validation/principal_v5_temporalA/brow_history_seed_isolation_v1/analysis_source.zip) / [核验脚本](../../assets/verify_v5_brow_history_seed_isolation.py)
'''
    RECORD.write_text(md, encoding='utf-8')
    write('derived_metrics.json', {'brow_only_response_mean_shift_squared_fraction': mean_energy,
                                  'full_history_response_mean_shift_squared_fraction': whole_mean_energy,
                                  'record_sha256': digest(RECORD)})
    print('E108 draft and chart ready')


def finalize():
    p, s, c, v, run = validate()
    assert RECORD.exists() and read(OUT/'visual_review.json')['status'] == 'PASS'
    assert not (OUT/'published.json').exists()
    assert digest(RECORD) == read(OUT/'derived_metrics.json')['record_sha256']
    line = '> **E-108完成：眉毛历史五维的局部传递**。固定非眉毛187维、第二窗噪声与音频，原192维逐值回放；眉毛单独历史变化与整段历史变化的次窗均值偏移高度同向（投影0.948、余弦0.995），主要是整窗均值移动，非高频抖动修复。4次新推理、1次回放、零更新，79源码与独立重算通过。下一项拆分历史均值/形状，尚未执行。见[完整记录](paper-workbench/records/'+RECORD.name+')。\n\n'
    path = ROOT/'PROGRESS.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-108完成' not in txt
    at = txt.index('\n\n')+2
    path.write_text(txt[:at]+line+txt[at:], encoding='utf-8')
    path = ROOT/'paper-workbench/tasks.md'; txt = path.read_text(encoding='utf-8')
    assert '**E-108完成' not in txt
    marker = '## 进行中 / 下一步\n\n'; assert marker in txt
    txt = txt.replace(marker, marker+line.replace('paper-workbench/records/', 'records/'), 1)
    txt = txt.replace('## 已完成\n\n', '## 已完成\n\n- [x] E-108完成眉毛五维历史单因素第二窗干预：参照192维精确回放、其余187维固定，4次新推理、零更新；指标独立复核。[记录](records/'+RECORD.name+')。\n', 1)
    path.write_text(txt, encoding='utf-8')
    for path, marker, row in [
        (ROOT/'paper-workbench/experiments.md', '|---|---|---|---|---|---|---|\n',
         f'| E-108 | 第二窗眉毛五维历史单因素隔离 | E-107五固定种子×四已见train链；固定其余187维和第二窗噪声，1回放+4新批采样 | 局部与整段历史引起的眉毛均值变化投影0.948、余弦0.995；局部响应98.79%平方能量是整窗均值 | [局部效果、逐配对与核验](records/{RECORD.name}) | 固定参考的一窗效应，非抖动修复/因果份额；幅度和jerk未同时证明改善 | **完成；零更新** |\n'),
        (ROOT/'paper-workbench/records/README.md', '|---|---|---|---|---|\n',
         f'| R-2026-09-25-106 | 2026-09-25 | [眉毛历史五维单因素次窗传递]({RECORD.name}) | E-108、E-107、继续授权 | 187维历史固定、参照精确回放；局部偏置传递明显，非高频抖动修复，79源码/独立核验、零更新 |\n')]:
        txt = path.read_text(encoding='utf-8')
        assert marker in txt and row not in txt
        path.write_text(txt.replace(marker, marker+row, 1), encoding='utf-8')
    write('published.json', {'status': 'PUBLISHED_VERIFIED_DESCRIPTIVE',
        'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'source_count': len(p['source_hashes']),
        'record_sha256': digest(RECORD), 'plot_sha256': digest(OUT/'brow_effect_alignment.png'),
        'summary_sha256': digest(OUT/'summary.json')})
    print('E108 workbench published')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('draft', 'finalize'))
    actions = {'draft': draft, 'finalize': finalize}
    actions[parser.parse_args().action]()
