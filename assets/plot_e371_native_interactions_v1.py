"""Standalone scientific plot of accepted small-matrix local relationships."""
from pathlib import Path
import json
import os
import sys
import time

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT))
from assets import analyze_e371_all_jerk_consolidation_v1 as p

SOURCE = 'assets/plot_e371_native_interactions_v1.py'


def short(metric):
    if metric.startswith('amplitude_absolute_error/'):
        return 'R fingers amplitude 0:10'
    _, kind, part, group = metric.split('/')
    names = {'face_reconstruction': 'Mouth', 'gesture_pose': 'Pose', 'gesture_jerk': 'Jerk',
             'gesture_acceleration': 'Accel', 'gesture_velocity': 'Velocity'}
    groups = {'mouth_jaw': '', 'left_fingers': 'L fingers ', 'right_fingers': 'R fingers ', 'right_arm': 'R arm ', 'all': 'Body '}
    return groups[group] + names[kind] + ' ' + part


def main():
    p.c.framework_free()
    began = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    sys.path.insert(0, str(ROOT / '.venv/Lib/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle
    s = p.read(p.NS + '/execution_summary_20261018_v1.json')
    bindings = [s['interaction_binding'], s['independent_CPU_review_binding']]
    for binding in bindings:
        p.c.require(p.c.snapshot(binding['path'])['binding'] == binding, 'Accepted plot input unchanged')
    review = p.read(s['independent_CPU_review_binding']['path'])
    p.c.require(review['status'] == 'PASS_E371_DECIMAL378_ANGLES_756_NATIVE_SLOPES_28_CAP_SCALES', 'Independent review passed')
    a = p.read(s['interaction_binding']['path'])
    labels = [short(k) + (' *' if k in p.PASSING else '') for k in a['metric_order']]
    cos = np.array(a['unit_gradient_cosines'])
    focus = a['all_jerk_against_other27']
    values = [r['cosine'] for r in focus]
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(18, 9), gridspec_kw={'width_ratios': [1.4, 1]}, layout='constrained')
    im = ax.imshow(cos, cmap='RdBu', vmin=-1, vmax=1, interpolation='nearest')
    ax.set_xticks(range(28), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(28), labels, fontsize=7)
    ax.add_patch(Rectangle((-.5, 18.5), 28, 1, fill=False, edgecolor='#409B68', linewidth=1.4))
    ax.add_patch(Rectangle((18.5, -.5), 1, 28, fill=False, edgecolor='#409B68', linewidth=1.4))
    ax.set_title('All 28 measured native-metric gradients\n115 opposing pairs among the 26 failed metrics', fontsize=12)
    cb = fig.colorbar(im, ax=ax, shrink=.65, pad=.02)
    cb.set_label('Gradient cosine (signed magnitude)', fontsize=9)
    y = np.arange(27)
    bar.barh(y, values, color=['#2878A8' if v >= 0 else '#C34D38' for v in values])
    bar.set_yticks(y, [short(r['other_metric']) + (' *' if r['other_current_passed'] else '') for r in focus], fontsize=8)
    bar.invert_yaxis()
    bar.axvline(0, color='#444444', linewidth=.7)
    bar.set_xlim(-.4, 1.05)
    bar.grid(axis='x', alpha=.2)
    bar.set_xlabel('Cosine with body-interior jerk gradient')
    bar.set_title('New body-interior jerk: 20 aligned / 7 opposing\n* = currently passing metric; still protected', fontsize=12)
    fig.suptitle('E346 local derivative evidence | Quality remains 147 / 173\nNo correction direction or finite-step safety established', fontsize=15)
    files = []
    for name in ('native_interactions_v1.png', 'native_interactions_v1.svg'):
        path = p.OUT / name
        p.c.require(not path.exists(), 'Unique plot artifact')
        fig.savefig(path, dpi=150, facecolor='white')
        files.append(p.c.snapshot(p.NS + '/' + name)['binding'])
    plt.close(fig)
    for binding in bindings:
        p.c.require(p.c.snapshot(binding['path'])['binding'] == binding, 'Plot inputs unchanged after render')
    p.c.require(time.monotonic() - began < 30 and 'torch' not in sys.modules, 'CPU-only small-metadata plot within30sec')
    receipt = p.save('plot_receipt_v1.json', dict(status='PASS_E371_STATIC_NATIVE_INTERACTION_FIGURE',
        source_binding=p.c.snapshot(SOURCE)['binding'], input_bindings=bindings, artifact_bindings=files,
        CPU_seconds=time.monotonic() - began, new_GPU_calls=0, new_network_calls=0, new_parameter_points=0,
        new_correction_solves=0, no_full_map_reread=True, paper_files_edited=False))
    print(json.dumps(dict(status='PASS_E371_PLOT', binding=receipt)), flush=True)


if __name__ == '__main__':
    main()
