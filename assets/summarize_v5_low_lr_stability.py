"""CPU-only before/after analysis for E093; no model loading or new sampling."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import continue_v5_memorization_low_lr as r
from summarize_v5_memorization_lr_pair import group_jerk


def main():
    previous = r.read(r.PARENT, 'report.json')
    current = r.read(r.OUT, 'report.json')
    assert current['status'] == 'LOW_LR_SECOND_ENDPOINT_COMPLETE_NOT_PRODUCTION'
    assert r.read(r.OUT, 'verification.json')['passed']
    records = {'6128': previous, '6640': current}
    summary = {'seconds': current['seconds'], 'updates': current['updates'],
        'two_consecutive_seen_passes': current['two_consecutive_seen_passes'],
        'means': {}, 'pass_counts': {}, 'paired_cases': [], 'mean_changes_pct': {}, 'group_jerk': {}}
    for split in ('seen', 'heldout'):
        summary['means'][split] = {step: record[split]['means'] for step, record in records.items()}
        summary['pass_counts'][split] = {step: {mode: sum(c['metrics']['pass'] for c in record[split]['cases'] if c['mode'] == mode)
            for mode in ('teacher', 'rolling')} for step, record in records.items()}
        for before, after in zip(previous[split]['cases'], current[split]['cases']):
            for key in ('mode', 'seed', 'chain'):
                assert before[key] == after[key]
            summary['paired_cases'].append({'split': split, **{k: before[k] for k in ('mode', 'seed', 'chain')},
                'before': before['metrics'], 'after': after['metrics']})
        summary['mean_changes_pct'][split] = {mode: {key: 100*(current[split]['means'][mode][key]/previous[split]['means'][mode][key]-1)
            for key in ('arm_jerk_ratio', 'arm_pose_rms_deg', 'finger_pose_rms_deg', 'face_rmse')}
            for mode in ('teacher', 'rolling')}
    bank = dict(np.load(r.OUT/'data.npz', allow_pickle=False))
    for step, directory in ((r.START, r.PARENT), (r.END, r.OUT)):
        summary['group_jerk'][str(step)] = {}
        for split in ('seen', 'heldout_train'):
            cases = group_jerk(directory, step, split, bank)
            summary['group_jerk'][str(step)][split] = {'cases': cases,
                'means': {mode: {group: float(np.mean([c[group] for c in cases if c['mode'] == mode]))
                    for group in ('arms', 'fingers')} for mode in ('teacher', 'rolling')}}
    summary['fixed_bridge_losses'] = {step: record['seen']['fixed_bridge_losses'] for step, record in records.items()}
    summary['limitations'] = current['limitations']
    summary['notes'] = ['Two preselected endpoints only; no measured claim about every intermediate step.',
        'Means of four case ratios, not ratios of pooled numerators.',
        'Old heldout train clips are descriptive; not independent confirmation.',
        'Finger jerk is descriptive and has no added quality gate.']
    r.save('summary.json', summary)
    plt.rcParams.update({'font.family': 'Microsoft YaHei', 'axes.unicode_minus': False,
        'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout='constrained')
    specs = [
        ('seen', 'arm_jerk_ratio', '已见：手臂段内抖动', 'jerk / GT', 1.5),
        ('seen', 'finger_jerk', '已见：手指段内抖动（描述项）', 'jerk / GT', 1.),
        ('seen', 'arm_pose_rms_deg', '已见：手臂姿态误差', 'RMS / 度', None),
        ('seen', 'arm_excursion_ratio', '已见：动作幅度', '窗口内幅度 / GT', .8),
        ('seen', 'face_rmse', '已见：表情误差', '系数 RMSE', None),
        ('heldout', 'arm_jerk_ratio', '旧留出：手臂抖动（跟踪）', 'jerk / GT', 1.5)]
    for ax, (split, key, title, ylabel, ref) in zip(axes.flat, specs):
        for mode, shift, color, label in [('teacher', -.16, '#477fbb', '真实历史'), ('rolling', .16, '#d66b8c', '自身历史')]:
            for xi, step in enumerate(('6128', '6640')):
                if key == 'finger_jerk':
                    vals = [c['fingers'] for c in summary['group_jerk'][step]['seen']['cases'] if c['mode'] == mode]
                else:
                    vals = [c['metrics'][key] for c in records[step][split]['cases'] if c['mode'] == mode]
                mean = float(np.mean(vals))
                ax.bar(xi+shift, mean, .29, color=color, alpha=.82, label=label if xi == 0 else None)
                ax.scatter(np.full(len(vals), xi+shift), vals, s=24, c=color, edgecolor='white', zorder=3)
                ax.annotate(f'{mean:.4f}' if key == 'face_rmse' else f'{mean:.3f}',
                    (xi+shift, max(mean, max(vals))), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=9)
        if ref is not None:
            ax.axhline(ref, color='#ae945d', ls=':', label='GT参照' if key == 'finger_jerk' else '原筛线')
        if key == 'arm_excursion_ratio':
            ax.axhline(1., color='#759173', ls='--', label='GT参照')
        ax.set_xticks([0, 1], ['6128步\n首个低LR终点', '6640步\n同LR再512步'])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y', alpha=.14)
        ax.margins(y=.35)
        if key == 'arm_excursion_ratio':
            ax.set_ylim(0, 1.65)
        ax.legend(fontsize=8, loc='upper right')
    fig.suptitle('v5 低学习率第二终点：固定 2e-5、数据与损失，完整续接 Adam\n相同两条链 × 两个种子 · RK4/50 · 无后处理 · 散点为逐例，柱和数字为均值', fontsize=16)
    fig.savefig(r.OUT/'second_endpoint_comparison.png', dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('paired_cases', 'group_jerk', 'fixed_bridge_losses')}, indent=2))


if __name__ == '__main__':
    main()
