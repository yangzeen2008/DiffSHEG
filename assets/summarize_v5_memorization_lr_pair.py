"""CPU-only paired E092 report and figure; no model loading or new sampling."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_v5_memorization_lr_pair as p


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def group_jerk(directory, step, split, bank):
    rows = []
    with np.load(directory/f'{split}_step{step}_outputs.npz', allow_pickle=False) as outputs:
        for mode in ('teacher', 'rolling'):
            for seed in p.b.SEEDS:
                for chain in range(2):
                    pv = p.b.velocity(p.b.rotations(outputs[f'{mode}_{seed}'][:, chain], bank)[:, 20:30])
                    gv = p.b.velocity(p.b.rotations(outputs['target'][:, chain], bank)[:, 20:30])
                    pj, gj = np.diff(pv, n=2, axis=1), np.diff(gv, n=2, axis=1)
                    row = {'mode': mode, 'seed': seed, 'chain': chain}
                    for group, joints in [('arms', p.b.ARMS), ('fingers', p.b.FINGERS)]:
                        row[group] = float(np.sqrt(np.mean(pj[:, :, joints]**2)) /
                                           max(np.sqrt(np.mean(gj[:, :, joints]**2)), 1e-8))
                    rows.append(row)
    return rows


def main():
    report = load(p.OUT/'report.json')
    assert report['status'] == 'PAIRED_LR_COMPLETE_NOT_PRODUCTION'
    assert report['source_unchanged'] and report['same_updates_batches_and_first_gradient']
    protocol = load(p.OUT/'protocol.json')
    assert p.sources() == protocol['source_hashes']
    baseline = load(p.PARENT/'report.json')
    old_tracking = load(p.PARENT/'tracking_completion_v2/report.json')
    assert old_tracking['model_state_sha256'] == baseline['final_state_sha256']
    records = {'baseline': {'seen': baseline['history'][-1], 'heldout': old_tracking['evaluation']}}
    records.update(report['branches'])
    summary = {'seconds': report['seconds'], 'updates_per_branch': p.COUNT,
               'start_step': p.START, 'end_step': p.END, 'means': {}, 'pass_counts': {},
               'paired_cases': [], 'relative_changes': {}, 'group_jerk_descriptive': {}}
    for split in ('seen', 'heldout'):
        summary['means'][split] = {name: record[split]['means'] for name, record in records.items()}
        summary['pass_counts'][split] = {name: {mode: sum(r['metrics']['pass'] for r in record[split]['cases']
            if r['mode'] == mode) for mode in ('teacher', 'rolling')} for name, record in records.items()}
        for index, control in enumerate(records['control'][split]['cases']):
            candidate = records['low_lr'][split]['cases'][index]
            parent = records['baseline'][split]['cases'][index]
            for key in ('mode', 'seed', 'chain'):
                assert control[key] == candidate[key] == parent[key]
            summary['paired_cases'].append({'split': split, **{k: control[k] for k in ('mode', 'seed', 'chain')},
                'baseline': parent['metrics'], 'control': control['metrics'], 'low_lr': candidate['metrics'],
                'low_vs_control_jerk_pct': 100*(candidate['metrics']['arm_jerk_ratio']/control['metrics']['arm_jerk_ratio']-1)})
        summary['relative_changes'][split] = {}
        for comparator in ('baseline', 'control'):
            summary['relative_changes'][split]['low_lr_vs_'+comparator] = {mode: {
                key: 100*(records['low_lr'][split]['means'][mode][key]/records[comparator][split]['means'][mode][key]-1)
                for key in ('arm_jerk_ratio', 'arm_pose_rms_deg', 'finger_pose_rms_deg', 'face_rmse')}
                for mode in ('teacher', 'rolling')}
    bank = dict(np.load(p.OUT/'control/data.npz', allow_pickle=False))
    for name in ('baseline', 'control', 'low_lr'):
        directory = p.PARENT if name == 'baseline' else p.OUT/name
        step = p.START if name == 'baseline' else p.END
        summary['group_jerk_descriptive'][name] = {}
        for split in ('seen', 'heldout_train'):
            location = directory/'tracking_completion_v2' if name == 'baseline' and split == 'heldout_train' else directory
            rows = group_jerk(location, step, split, bank)
            summary['group_jerk_descriptive'][name][split] = {'cases': rows, 'means': {mode: {
                group: float(np.mean([r[group] for r in rows if r['mode'] == mode]))
                for group in ('arms', 'fingers')} for mode in ('teacher', 'rolling')}}
    summary['fixed_bridge_losses'] = {name: record['seen']['fixed_bridge_losses'] for name, record in records.items()}
    summary['notes'] = ['Means are means of four case ratios, not ratio of means.',
        'Old heldout train clips already observed: tracking only, not independent confirmation.',
        'Group jerk is descriptive; original quality gate unchanged.', 'One endpoint per branch; no stability or convergence claim.']
    p.write_json(p.OUT, 'summary.json', summary)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
        'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained')
    names = ('baseline', 'control', 'low_lr')
    labels = ['共同起点\n5616步', '原学习率 2e-4\n+512步', '低学习率 2e-5\n+512步']
    x = np.arange(3)
    for ax, split, key, title, ylabel in (
        (axes[0, 0], 'seen', 'arm_jerk_ratio', '已见片段：段内抖动', '手臂 jerk / GT'),
        (axes[0, 1], 'seen', 'arm_pose_rms_deg', '已见片段：姿态误差', '手臂 RMS / 度'),
        (axes[1, 0], 'seen', 'arm_excursion_ratio', '已见片段：动作幅度', '窗口内幅度 / GT'),
        (axes[1, 1], 'heldout', 'arm_jerk_ratio', '旧留出片段：描述性跟踪', '手臂 jerk / GT')):
        for mode, shift, color, label in [('teacher', -.16, '#487bb8', '真实历史'), ('rolling', .16, '#d26283', '自身历史')]:
            means = [records[n][split]['means'][mode][key] for n in names]
            ax.bar(x+shift, means, .29, color=color, alpha=.8, label=label)
            for xi, name, mean in zip(x+shift, names, means):
                vals = [r['metrics'][key] for r in records[name][split]['cases'] if r['mode'] == mode]
                ax.scatter(np.full(len(vals), xi), vals, color=color, edgecolor='white', s=26, zorder=3)
                ax.text(xi, max(mean, max(vals))+.02, f'{mean:.3f}', ha='center', fontsize=9)
        if key == 'arm_jerk_ratio':
            ax.axhline(1.5, color='#ad9155', ls=':', label='原筛线 1.5×')
        if key == 'arm_excursion_ratio':
            ax.axhline(1., color='#82977e', ls='--', label='GT参照')
            ax.axhline(.8, color='#ad9155', ls=':', label='原幅度筛线')
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.14)
        ax.margins(y=.16)
        if key == 'arm_excursion_ratio':
            ax.set_ylim(0, 1.45)
        ax.legend(fontsize=8, loc='upper right')
    fig.suptitle('v5 学习率配对：相同模型、Adam状态、训练批次与随机流\n两条链 × 两个种子 · RK4/50 · 无后处理 · 散点为逐例，柱为均值', fontsize=15)
    fig.savefig(p.OUT/'paired_comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('paired_cases', 'group_jerk_descriptive', 'fixed_bridge_losses')}, indent=2))


if __name__ == '__main__':
    main()
