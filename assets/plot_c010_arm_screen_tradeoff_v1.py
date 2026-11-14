"""Illustrate all saved signed-amplitude cases; no new scores or thresholds."""
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/c010_arm_screen_tradeoff_20261025'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = json.loads((OUT / 'descriptive_result_v1.json').read_text('utf8'))
    for suffix in ('png', 'pdf'):
        if (OUT / ('signed_amplitude_v1.' + suffix)).exists():
            raise ValueError('Exclusive figure output required')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout='constrained')
    for ax, arm, title in zip(axes, ('left_arm', 'right_arm'), ('Left arm', 'Right arm')):
        rows = [r for r in data['amplitude_rows'] if r['scope'] == 'full' and r['arm'] == arm]
        xs = [r['baseline_over_GT'] for r in rows]
        ys = [r['change_radians'] * 180 / math.pi * 1000 for r in rows]
        lower = min(min(ys) * 1.15, -.1)
        upper = max(max(ys) * 1.15, .25)
        xmin, xmax = min(min(xs) * .9, .8), max(max(xs) * 1.05, 1.1)
        ax.fill_between([xmin, 1], [lower, lower], [0, 0], color='#fee2e2', alpha=.7)
        for seed, marker, color in ((1234, 'o', '#2563eb'), (4321, '^', '#0f766e')):
            chosen = [r for r in rows if r['seed'] == seed]
            ax.scatter([r['baseline_over_GT'] for r in chosen],
                       [r['change_radians'] * 180 / math.pi * 1000 for r in chosen],
                       marker=marker, color=color, label=f'Seed {seed}', s=38, edgecolors='white', linewidths=.4)
        ax.axvline(1, color='#64748b', linestyle='--', linewidth=1)
        ax.axhline(0, color='#64748b', linewidth=1)
        ax.set(xlim=(xmin, xmax), ylim=(lower, upper), xlabel='Baseline amplitude / matched GT',
               ylabel='Candidate minus baseline amplitude (millidegrees)', title=title)
        ax.text(.03, .03, 'Shaded: already below GT, then reduced further', transform=ax.transAxes, fontsize=8)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, loc='upper left')
    fig.suptitle('Saved 8-update screen: amplitude changes in all 16 paired cases', fontsize=13)
    fig.supxlabel('SO(3) pairwise RMS over 60 committed frames. Eight sources × two seeds; cases are correlated.', fontsize=9)
    fig.savefig(OUT / 'signed_amplitude_v1.png', dpi=180)
    fig.savefig(OUT / 'signed_amplitude_v1.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
