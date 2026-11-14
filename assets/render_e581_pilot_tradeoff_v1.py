"""Render existing, fully retained paired pilot results; no new experiment."""
from pathlib import Path
import hashlib
import json
import math
import os
import time

ROOT = Path(__file__).resolve().parents[1]
NS = 'logs/e581_saved_pilot_tradeoff_20261020'
SELF = 'assets/render_e581_pilot_tradeoff_v1.py'


def binding(path):
    raw = (ROOT / path).read_bytes()
    return dict(path=path, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf8'))


def main():
    began = time.monotonic()
    r = read(NS + '/descriptive_tradeoff_v1.json')
    for b in r['case_bindings'] + [r['score_binding']]:
        if binding(b['path']) != b:
            raise RuntimeError('Changed input ' + b['path'])
    rows = [read(b['path']) for b in r['case_bindings']]
    assert len(rows) == 64
    # CPU rasterization only; importing this source never imports a model or framework.
    os.environ['MPLBACKEND'] = 'Agg'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), sharey=True)
    sources = sorted(r['sourcewise'], key=lambda s: s['source_index'])
    seeds = (144123, 244123)
    labels = [s['clip'] for s in sources] + ['Equal-source overall']
    plotted = []
    for ax, field, label in zip(axes, ('pose_RMS_radians', 'face_RMSE_coefficients'),
                               ('Pose RMS (47 joints)', 'Face RMSE (51 coefficients)')):
        points = []
        for i, source in enumerate(sources):
            seed_changes = []
            arm_means = {}
            for recipe in ('x0', 'velocity'):
                selected = [row for row in rows if (row['source_index'], row['step'], row['recipe']) == (source['source_index'], 240, recipe)]
                assert len(selected) == 2 and {s['seed'] for s in selected} == set(seeds)
                arm_means[recipe] = math.fsum(s[field] for s in selected)/2
            change = 100 * (arm_means['x0']/arm_means['velocity'] - 1)
            for j, seed in enumerate(seeds):
                pair = {row['recipe']: row[field] for row in rows if (row['source_index'], row['step'], row['seed']) == (source['source_index'], 240, seed)}
                v = 100 * (pair['x0']/pair['velocity'] - 1)
                seed_changes.append(v)
                ax.scatter(v, i + (-.08 if j == 0 else .08), s=24, facecolors='none', edgecolors='#8d99a6', linewidths=.9, zorder=2)
            color = '#bc5828' if change > 0 else '#158078'
            ax.plot([0, change], [i, i], color=color, lw=3, alpha=.8, zorder=1)
            ax.scatter(change, i, marker='D', s=40, color=color, zorder=3)
            points.extend(seed_changes + [change])
            plotted.append(dict(metric=field, source_index=source['source_index'], clip=source['clip'], mean_RMS_relative_change_percent=change,
                                two_seed_relative_changes_percent=seed_changes, x0_mean_RMS=arm_means['x0'], velocity_mean_RMS=arm_means['velocity']))
        overall = r['original_RMS_summaries'][field]['240']
        change = 100 * (overall['ratio_x0_over_velocity'] - 1)
        ax.scatter(change, 8, marker='D', s=70, color='#242b36', zorder=3)
        ax.annotate(f'{change:+.2f}%', (change, 8), xytext=(7, 0), textcoords='offset points', va='center', fontsize=11, weight='bold')
        points += [change, 0]
        lo, hi = min(points), max(points)
        pad = max(1.2, (hi-lo)*.16)
        ax.set_xlim(lo-pad, hi+pad)
        ax.set_ylim(8.65, -.65)
        ax.axvline(0, color='#667080', lw=1, linestyle='--')
        ax.axhline(7.5, color='#d9dde3', lw=.9)
        ax.set_title(label, loc='left', fontsize=13, weight='bold', pad=12)
        ax.set_xlabel('Relative error change: x0 / velocity - 1 (lower is better)', fontsize=10)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:+g}%'))
        ax.grid(axis='x', color='#e5e8ed', lw=.7)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#b8c0ca')
        ax.tick_params(axis='y', length=0, pad=10)
    axes[0].set_yticks(range(9), labels, fontsize=10)
    fig.suptitle('Terminal paired pilot: x0 versus velocity', fontsize=18, weight='bold', x=.02, ha='left', y=.98)
    fig.text(.02, .922, 'All 8 exposed development sources; 240 updates per recipe; fixed terminal checkpoints.', fontsize=11, color='#4b5665')
    fig.text(.02, .055, 'Diamonds: ratio of the two-seed mean errors. Open circles: individual paired seeds (not confidence intervals).', fontsize=10, color='#4b5665')
    fig.text(.02, .023, 'Overall: mean seeds within source, then equal-source averaging before taking the ratio. No clips or seeds excluded.', fontsize=10, color='#4b5665')
    fig.subplots_adjust(left=.215, right=.98, top=.85, bottom=.16, wspace=.18)
    out = ROOT / NS
    artifacts = []
    for suffix in ('png', 'svg'):
        path = out / ('terminal_paired_tradeoff_v1.' + suffix)
        with path.open('xb') as stream:
            fig.savefig(stream, format=suffix, dpi=170, facecolor='white', metadata={'Date': None} if suffix == 'svg' else None)
        artifacts.append(binding(path.relative_to(ROOT).as_posix()))
    plt.close(fig)
    record = dict(status='RENDERED_EXISTING_E580_RESULTS_ALL_SOURCES', source_binding=binding(SELF), audit_binding=binding(NS+'/descriptive_tradeoff_v1.json'),
                  case_bindings=r['case_bindings'], artifact_bindings=artifacts, plotted_values=plotted,
                  original_scientific_status='PILOT_NOT_PROMISING', cases_retained=64, terminal_cases_plotted=32,
                  source_order='original source index, not outcome sorted', no_confidence_intervals=True,
                  new_GPU_calls=0, new_training_updates=0, new_generation=0, excluded_sources=[], excluded_seeds=[],
                  CPU_seconds=time.monotonic()-began)
    with (out / 'visualization_receipt_v1.json').open('x', encoding='utf8') as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
    print(json.dumps(dict(status=record['status'], artifacts=artifacts, seconds=record['CPU_seconds']), ensure_ascii=False))


if __name__ == '__main__':
    main()
