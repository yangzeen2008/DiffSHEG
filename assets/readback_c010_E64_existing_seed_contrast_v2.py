"""Independent math.fsum readback of observed fields and vector comparisons."""
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require


def read(p):
    return json.loads(Path(p).read_text('utf8'))


def main():
    started = time.monotonic()
    run = Path(read(ROOT/'logs/c010_E64_existing_seed_contrast_CPU_20261027/launch_pointer_v1.json')['run_root'])
    out = run/'two_existing_seed_analysis_v2'
    p, r = read(out/'plan_v1.json'), read(out/'result_v1.json')
    checks, errors = 0, []
    def close(a, b):
        nonlocal checks
        error = abs(a-b)
        require(error <= 1e-12+1e-10*max(abs(a), abs(b)), 'Independent fsum numerical agreement')
        checks += 1
        errors.append(error)
    v1 = ROOT/'assets/analyze_c010_E64_existing_seed_contrast_v1.py'
    v2 = ROOT/'assets/analyze_c010_E64_existing_seed_contrast_v2.py'
    repaired = v1.read_text('utf8')
    for before, after, count in read(run/'CPU_analysis_repair_v2.json')['exact_text_changes']:
        require(repaired.count(before) == count, 'Exact declared CPU-only repair')
        repaired = repaired.replace(before, after)
    require(repaired == v2.read_text('utf8'), 'Only timer variable and exclusive output changed')
    bindings = [file_binding(x) for x in [Path(__file__), out/'plan_v1.json', out/'result_v1.json',
        out/'derived_observed_vectors_v1.npz', run/'CPU_analysis_repair_v2.json', v1, v2]]
    for binding in p['bindings']+r['bindings']:
        require(file_binding(binding['path']) == binding, 'Bound observation inputs preserved')
    import numpy as np
    with np.load(out/'derived_observed_vectors_v1.npz', allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    ids = dict(left_arm=list(range(12, 24)), right_arm=list(range(12)), all_arms=list(range(24)))
    # Confirm canonical coordinate order independently from the bound protocol.
    protocol = read(run/'enabled_protocol_v1.json')
    require(protocol['arm_coordinates'] == list(range(9, 21))+list(range(75, 87)), 'Frozen original group coordinate order')
    import ast
    layout = ROOT/'datasets/beat_bvh_layout.py'
    names = ast.literal_eval(next(n.value for n in ast.parse(layout.read_text('utf8')).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'CANONICAL_SPINE_NECK_141_JOINTS' for t in n.targets)))
    for group, prefix in [('left_arm', 'L'), ('right_arm', 'R')]:
        require(all(names[protocol['arm_coordinates'][i]//3].startswith(prefix) for i in ids[group]), 'Canonical named handedness')
    bindings.append(file_binding(layout))
    def dot(x, y):
        return math.fsum(float(a)*float(b) for a, b in zip(x.flat, y.flat))
    def cos(x, y):
        denom = math.sqrt(dot(x, x)*dot(y, y))
        return None if denom == 0 else dot(x, y)/denom
    weights = data['weights']
    for row in r['instantaneous_windows']:
        w, group = row['window'], row['group']
        x, y = (data['seed%d_w%d_direct_field' % (seed, w)][..., ids[group]] for seed in (1234, 4321))
        pair = []
        for field, key in [(x, 'seed1234'), (y, 'seed4321')]:
            means = np.empty((50, 4, 1, field.shape[-1]), dtype=np.float64)
            total, constant, ac = [], [], []
            for i in range(50):
                for j in range(4):
                    block = field[i, j]
                    avg = [math.fsum(float(v) for v in block[:, c])/len(block) for c in range(block.shape[-1])]
                    means[i, j, 0] = avg
                    weight = float(weights[i, j])
                    total.append(weight*dot(block, block)/block.size)
                    constant.append(weight*math.fsum(v*v for v in avg)/len(avg))
                    ac.append(weight*math.fsum((float(block[t, c])-avg[c])**2
                              for t in range(len(block)) for c in range(block.shape[-1]))/block.size)
            a, b, c = math.fsum(total), math.fsum(constant), math.fsum(ac)
            close(math.sqrt(a), row[key]['RMS'])
            close(math.sqrt(c), row[key]['AC_RMS'])
            close(b/a, row[key]['constant_fraction'])
            close(a, b+c)
            pair.append(means)
        def weighted_cos(a, b):
            nums, aa, bb = [], [], []
            for i in range(50):
                for j in range(4):
                    weight = float(weights[i, j]); u, v = a[i, j], b[i, j]
                    nums.append(weight*dot(u, v)/u.size)
                    aa.append(weight*dot(u, u)/u.size)
                    bb.append(weight*dot(v, v)/v.size)
            return math.fsum(nums)/math.sqrt(math.fsum(aa)*math.fsum(bb))
        mx, my = pair
        for name, a, b in [('cross_seed_cosine', x, y), ('cross_seed_DC_cosine', mx, my),
                            ('cross_seed_AC_cosine', x-mx, y-my)]:
            close(weighted_cos(a, b), row[name])
    # Reconstruct each stored direct integral using the original actual grid.
    with np.load(run/'actual_run/trace_arrays_v1.npz', allow_pickle=False) as z:
        grid = z['solver_grid'].astype(np.float64)
    h = np.diff(grid); rk = [1., 2., 2., 1.]
    for seed in (1234, 4321):
        for w, (a, b) in enumerate(p['segments']):
            field = data['seed%d_w%d_direct_field' % (seed, w)]
            direct = data['seed%d_direct' % seed]
            for t in range(b-a):
                for c in range(24):
                    value = math.fsum(float(field[i, j, t, c])*float(h[i])*rk[j]/6 for i in range(50) for j in range(4))
                    close(value, float(direct[a+t, c]))
        remainder = data['seed%d_endpoint_remainder' % seed]
        close(float(np.max(np.abs(direct+remainder-data['seed%d_actual_increment' % seed]))), 0.)
    def ac(x):
        out = x.copy()
        for a, b in p['segments']:
            for c in range(x.shape[-1]):
                out[a:b, c] -= math.fsum(float(v) for v in x[a:b, c])/(b-a)
        return out
    for row in r['integrated_and_actual_vectors']:
        x, y = (data['seed%d_%s' % (seed, row['term'])][:, ids[row['group']]] for seed in (1234, 4321))
        ax, ay = ac(x), ac(y)
        for key, a, b in [('seed1234', x, ax), ('seed4321', y, ay)]:
            close(math.sqrt(dot(a, a)/a.size), row[key]['RMS'])
            close(math.sqrt(dot(b, b)/b.size), row[key]['segment_AC_RMS'])
        close(cos(x, y), row['cross_seed_cosine'])
        close(cos(ax, ay), row['cross_seed_segment_AC_cosine'])
    for binding in bindings:
        require(file_binding(binding['path']) == binding, 'CPU result sources unchanged')
    require(not any(n.split('.')[0] in ('torch', 'models', 'trainers', 'datasets', 'scipy') for n in sys.modules), 'No model or geometry rescoring')
    require(time.monotonic()-started < 60, 'CPU60s readback bound')
    receipt = dict(status='INDEPENDENT_FSUM_TWO_SEED_FIELD_AND_VECTOR_READBACK_PASS', checks=checks,
        max_absolute_error=max(errors), CPU_seconds=time.monotonic()-started,
        native_model_replayed=False, new_fields=0, new_AD=0, new_updates=0, new_labels=0,
        native_original_replay_unchanged=True, v1_CPU_failure_preserved=True,
        bindings=bindings)
    bounded_json(out/'scalar_readback_v2.json', receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != 'bindings'}, ensure_ascii=True))


if __name__ == '__main__':
    main()
