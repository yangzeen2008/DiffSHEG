"""Independent80-digit numerical Adam formula from exported scalar inputs."""
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
OUT = ROOT/'logs/c010_E64_noise_Adam_readout_CPU_20261027'


def read(p): return json.loads(Path(p).read_text('utf8'))


def main():
    started = time.monotonic()
    p, r = read(OUT/'plan_v1.json'), read(OUT/'result_v1.json')
    for b in r['bindings']:
        require(file_binding(b['path']) == b, 'Original formula result bindings')
    import numpy as np
    with np.load(OUT/'derived_numeric_inputs_v1.npz', allow_pickle=False) as z:
        require(set(z.files) == {'m64', 'v64', 'g1', 'g2', 'mean_FP32'}, 'Numerical inputs only; no hypothetical parameters')
        data = {key: z[key] for key in z.files}
    require(all(v.shape == (34392,) and v.dtype == np.float64 and np.isfinite(v).all() for v in data.values())
            and np.all(data['v64'] >= 0), 'Finite full original coordinate inputs')
    gradients = {k: data[k] for k in ('g1', 'g2', 'mean_FP32')}
    gradients['mean_exact_FP64'] = (data['g1']+data['g2'])/2
    deltas = {}
    with localcontext() as ctx:
        ctx.prec = 80
        opt = p['optimizer_metadata']
        b1, b2 = (Decimal(str(v)) for v in opt['betas'])
        lr, eps = Decimal(str(opt['learning_rate'])), Decimal(str(opt['eps']))
        c1, c2 = 1-b1**65, 1-b2**65
        for key, gradient in gradients.items():
            values = []
            for m0, v0, raw in zip(data['m64'], data['v64'], gradient):
                m0, v0, raw = (Decimal.from_float(float(v)) for v in (m0, v0, raw))
                m = b1*m0+(1-b1)*raw
                v = b2*v0+(1-b2)*raw*raw
                values.append(float(-lr*(m/c1)/((v/c2).sqrt()+eps)))
            deltas[key] = np.array(values)
    checks, errors = 0, []
    def close(a, b):
        nonlocal checks
        error = abs(a-b)
        require(error <= 1e-12+1e-10*max(abs(a), abs(b)), 'Independent Decimal formula aggregate agreement')
        checks += 1; errors.append(error)
    def dot(a, b): return math.fsum(float(x)*float(y) for x, y in zip(a, b))
    def norm(x): return math.sqrt(dot(x, x))
    def cos(a, b): return dot(a, b)/(norm(a)*norm(b))
    for key, delta in deltas.items():
        close(norm(gradients[key]), r['formula_rows'][key]['raw_gradient_L2'])
        require(norm(gradients[key]) < .5, 'No clipping active at this point')
        close(norm(delta), r['formula_rows'][key]['Adam_formula_L2'])
        close(cos(delta, -gradients[key]), r['formula_rows'][key]['cosine_formula_to_negative_its_gradient'])
    a, b, mean = deltas['g1'], deltas['g2'], deltas['mean_FP32']
    average_of_formulas = (a+b)/2
    c = r['comparison']
    close(cos(gradients['g1'], gradients['g2']), c['raw_gradient_cosine'])
    close(cos(a, b), c['Adam_formula_g1_g2_cosine'])
    close(norm(a-b)/(norm(a)+norm(b)), c['Adam_formula_g1_g2_relative_difference'])
    require(int(np.sum(a*b < 0)) == c['Adam_formula_sign_disagreements'], 'Unthresholded formula sign counts')
    close(cos(mean, average_of_formulas), c['mean_gradient_formula_vs_mean_individual_formulas_cosine'])
    close(norm(mean-average_of_formulas)/norm(mean), c['mean_gradient_formula_vs_mean_individual_relative_difference'])
    close(norm(mean-deltas['mean_exact_FP64'])/norm(deltas['mean_exact_FP64']), c['mean_FP32_vs_exact_formula_relative_difference'])
    checks += 1
    for block in r['blocks']:
        sl = slice(block['start'], block['stop'])
        close(cos(gradients['g1'][sl], gradients['g2'][sl]), block['raw_gradient_cosine'])
        close(cos(a[sl], b[sl]), block['Adam_formula_cosine'])
        for key, delta in deltas.items():
            close(norm(delta[sl]), block['Adam_formula_norms'][key])
        require(int(np.sum(a[sl]*b[sl] < 0)) == block['sign_disagreements'], 'All four blocks retained')
        checks += 1
    for binding in p['bindings']:
        require(file_binding(binding['path']) == binding, 'Original state/container/source preserved')
    require(not any(name.split('.')[0] in ('torch', 'models', 'datasets', 'trainers', 'scipy') for name in sys.modules), 'No optimizer, Torch, model or geometry execution')
    require(time.monotonic()-started < 60, 'CPU60s Decimal readback bound')
    receipt = dict(status='INDEPENDENT_DECIMAL_ADAM_FORMULA_SCALAR_AND_BLOCK_READBACK_PASS',
        decimal_precision=80, coordinate_formula_values_computed=34392*4, scalar_checks=checks,
        max_absolute_scalar_error=max(errors), GPU_kernel_bitwise_equivalence_claimed=False,
        actual_Adam_step_executed=False, candidate_parameters_or_update_vectors_exported=False,
        new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0,
        CPU_seconds=time.monotonic()-started,
        bindings=[file_binding(path) for path in [Path(__file__), OUT/'plan_v1.json', OUT/'result_v1.json', OUT/'derived_numeric_inputs_v1.npz']])
    bounded_json(OUT/'scalar_readback_v1.json', receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != 'bindings'}, ensure_ascii=True))


if __name__ == '__main__': main()
