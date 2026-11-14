"""Post-exit scalar audit of two actual raw full-ES gradients, no updates."""
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
OUT = ROOT/'logs/c010_E64_fixed_noise_gradients_CPU_v2_20261027'


def read(path):
    return json.loads(Path(path).read_text('utf8'))


def main():
    started = time.monotonic()
    root = Path(read(OUT/'launch_pointer_v1.json')['run_root'])
    actual = root/'actual_run'
    require((actual/'completion_v1.json').is_file(), 'Complete native chain before independent readback')
    p, g, comparison = (read(path) for path in [root/'enabled_protocol_v1.json', actual/'generation_result_v1.json', actual/'gradient_comparison_v1.json'])
    require(g['failure'] is None and (g['fields'], g['AD_attempts'], g['completed_gradients']) == (9600, 2, 2)
            and g['updates'] == g['optimizer_instances'] == g['development_label_payload_reads'] == 0
            and g['label_payload_reads'] == 2 and g['states_unchanged'] and g['global_rng_unchanged'], 'Native two-gradient zero-update provenance')
    import numpy as np
    names = ('layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias')
    shapes = ((64, 512), (64,), (24, 64), (24,))
    arrays, bindings = [], [file_binding(Path(__file__)), file_binding(root/'enabled_protocol_v1.json')]
    for index, (saved, draw) in enumerate(zip(g['saved'], p['draws'])):
        b = saved['gradient_binding']; require(file_binding(b['path']) == b and saved['pair_seed'] == draw['pair_seed'], 'Two exact original draws')
        with np.load(b['path'], allow_pickle=False) as z:
            require(tuple(z.files) == names, 'Complete original four-block order')
            blocks = [z[name] for name in names]
        require(all(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all() for x, shape in zip(blocks, shapes)), 'Original finite FP32 raw gradients')
        receipt = saved['pair_receipt']
        expected = {key: p['data']['train'][0][key] for key in ('clip', 'source_speaker_id', 'window_indices')}
        require(receipt['source_identity'] == expected and receipt['pair_seed'] == draw['pair_seed']
                and receipt['distinct_full_draws'] == 2 and receipt['cold_start_each']
                and receipt['own_observed_histories_checked'] and receipt['labels_read_after_both_returns']
                and receipt['head_shared_and_unchanged'] and saved['fields'] == 4800, 'Same-state original source/full-own-history pair receipts')
        if index == 0:
            require(saved['objective_values'] == draw['existing_scalar_values'], 'Original E64 monitor exact scalar replay')
        arrays.append([x.astype(np.float64).ravel() for x in blocks]); bindings.append(b)
    checks, errors = 0, []
    def close(a, b):
        nonlocal checks
        error = abs(a-b)
        require(error < 1e-11+1e-10*max(abs(a), abs(b)), 'Independent fsum arithmetic agreement')
        errors.append(error); checks += 1
    def dot(x, y): return math.fsum(float(a)*float(b) for a, b in zip(x, y))
    def norm(x): return math.sqrt(dot(x, x))
    a, b = (np.concatenate(blocks) for blocks in arrays)
    average = (a+b)/2
    na, nb, nm = norm(a), norm(b), norm(average)
    for i, n in enumerate((na, nb)):
        close(n, comparison['raw_norms'][i]); close(n, g['saved'][i]['raw_gradient_L2'])
    close(nm, comparison['mean_raw_norm'])
    close(dot(a, b)/(na*nb), comparison['cosine'])
    close(2*nm/(na+nb), comparison['mean_cancellation_ratio'])
    close(na/nb, comparison['norm_ratio'])
    sm, sa, sb = (min(1., .5/(n+1e-6)) for n in (nm, na, nb))
    cm = average*sm; mc = (a*sa+b*sb)/2
    close(norm(cm), comparison['average_then_clip_norm'])
    close(norm(mc), comparison['separately_clip_then_average_norm'])
    close(norm(cm-mc), comparison['clip_order_difference_norm'])
    block_rows = []
    for name, x, y in zip(names, arrays[0], arrays[1]):
        nx, ny, nz = norm(x), norm(y), norm((x+y)/2)
        block_rows.append(dict(name=name, raw_norms=[nx, ny], mean_norm=nz,
            cosine=None if nx*ny == 0 else dot(x, y)/(nx*ny),
            cancellation_ratio=None if nx+ny == 0 else 2*nz/(nx+ny)))
    for binding in p['input_bindings']:
        require(file_binding(binding['path']) == binding, 'Frozen original model/head/data/source files unchanged')
    require(not any(n.split('.')[0] in ('torch', 'models', 'datasets', 'trainers', 'scipy') for n in sys.modules), 'No model/optimizer/gradient rerun')
    require(time.monotonic()-started < 120, 'CPU120s readback')
    bounded_json(root/'independent_gradient_readback_v1.json', dict(status='INDEPENDENT_RAW_GRADIENT_AND_MEAN_ORDER_READBACK_PASS',
        checks=checks, maximum_absolute_scalar_error=max(errors), blocks=block_rows,
        both_draws_fixed_same_source_and_head=True, original_monitor_exact_replay=True,
        population_gradient_variance_estimated=False, training_or_quality_admitted=False,
        new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0,
        CPU_seconds=time.monotonic()-started,
        bindings=bindings+[file_binding(actual/n) for n in ['completion_v1.json', 'generation_result_v1.json', 'gradient_comparison_v1.json']]))
    print(json.dumps(dict(checks=checks, max_error=max(errors), comparison=comparison, blocks=block_rows), ensure_ascii=True))


if __name__ == '__main__': main()
