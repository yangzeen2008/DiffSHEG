"""Read-only numerical Adam65 formula at saved E64, never an optimizer step.

No head/module construction, parameter assignment, optimizer, graph, sampler,
target, or candidate checkpoint. Export inputs and scalar summaries only.
"""
import ast
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.c010_es_owned_process import bounded_json, file_binding, require
RUN = ROOT/'logs/c010_E64_fixed_noise_gradients_single_20261026T211752Z'
ORIGIN = ROOT/'logs/c010_CE64_E59_suffix_authorized_single_20261026T184808Z'
OUT = ROOT/'logs/c010_E64_noise_Adam_readout_CPU_20261027'
NAMES = ('layers.0.weight', 'layers.0.bias', 'layers.2.weight', 'layers.2.bias')
SHAPES = ((64, 512), (64,), (24, 64), (24,))


def read(path):
    path = Path(path)
    require(path.stat().st_size < 8 << 20, 'Bounded saved metadata')
    return json.loads(path.read_text('utf8'))


def main():
    started = time.monotonic()
    require(not OUT.exists(), 'Exclusive CPU Adam formula readout')
    p = read(RUN/'enabled_protocol_v1.json')
    g = read(RUN/'actual_run/generation_result_v1.json')
    completed = read(RUN/'final_handoff_v1.json')
    opt = read(ORIGIN/'enabled_protocol_v1.json')['optimizer']
    require(completed['actual_updates'] == 0 and completed['actual_parameter_VJPs'] == 2
            and completed['resources_closed'] and g['failure'] is None, 'Two completed same-E64 raw estimates')
    validator = ROOT/'utils/c010_ce64_runtime_v1.py'
    bindings = [file_binding(path) for path in [Path(__file__), validator,
        ROOT/'utils/c010_arm_zero_update_pipeline.py', RUN/'enabled_protocol_v1.json', RUN/'final_handoff_v1.json',
        RUN/'actual_run/generation_result_v1.json', RUN/'actual_run/gradient_comparison_v1.json',
        ORIGIN/'enabled_protocol_v1.json']]+[p['endpoint']['binding']]+[x['gradient_binding'] for x in g['saved']]
    for b in bindings:
        require(file_binding(b['path']) == b, 'Freeze only small saved head/Adam and raw gradients')
    OUT.mkdir(exist_ok=False)
    plan = dict(status='SAVED_E64_ADAM65_NUMERICAL_FORMULA_ONLY_NOT_TRAINING', bindings=bindings,
        base_step=64, formula_step=65, optimizer_metadata=opt,
        cases=['g1', 'g2', 'mean_FP32', 'mean_exact_FP64'],
        formula_precision='FP64 arithmetic on exact saved FP32 moment/gradient inputs',
        not_bitwise_GPU_Adam_simulation=True, parameter_displacement_formula_readout_only=True,
        candidate_parameters_exported=False, no_model_or_optimizer_instance=True,
        no_parameter_or_moment_assignment=True, no_optimizer_step=True,
        no_quality_admission=True, original_quality_STOP_unchanged=True,
        CPU_seconds=60, RSS_bytes=1 << 30, output_bytes=8 << 20,
        new_models=0, new_fields=0, new_AD=0, new_updates=0, new_labels=0)
    bounded_json(OUT/'plan_v1.json', plan)
    import numpy as np
    import psutil
    import torch
    torch.set_num_threads(1)
    def check():
        require(time.monotonic()-started < 60 and psutil.Process().memory_info().rss < 1 << 30, 'CPU60s/1GiB')
        require(not torch.cuda.is_initialized(), 'No CUDA initialization')
    check()
    node = next(n for n in ast.parse(validator.read_text('utf8')).body if isinstance(n, ast.FunctionDef) and n.name == 'validate_bundle')
    ns = dict(NAMES=NAMES, SHAPES=SHAPES, require=require)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(validator), 'exec'), ns)
    raw = Path(p['endpoint']['binding']['path']).read_bytes()
    require(len(raw) == p['endpoint']['binding']['bytes'] and hashlib.sha256(raw).hexdigest() == p['endpoint']['binding']['sha256'], 'Hash/parse same small E64 container bytes')
    with torch.no_grad():
        bundle = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
        ns['validate_bundle'](bundle, p['endpoint'], opt, step=64)
    moments = bundle['optimizer']['state']
    m64 = np.concatenate([moments[i]['exp_avg'].numpy().astype(np.float64).ravel() for i in range(4)])
    v64 = np.concatenate([moments[i]['exp_avg_sq'].numpy().astype(np.float64).ravel() for i in range(4)])
    snapshots_before = {name: value.clone() for name, value in bundle['head'].items()}
    moment_before = [(moments[i]['exp_avg'].clone(), moments[i]['exp_avg_sq'].clone(), moments[i]['step'].clone()) for i in range(4)]
    gradients = []
    for saved in g['saved']:
        with np.load(saved['gradient_binding']['path'], allow_pickle=False) as z:
            require(tuple(z.files) == NAMES, 'All original four gradient blocks')
            blocks = [z[name] for name in NAMES]
        require(all(x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all() for x, shape in zip(blocks, SHAPES)), 'Finite exact raw FP32 gradient inputs')
        gradients.append(np.concatenate([x.ravel() for x in blocks]))
    a, b = gradients
    exact = (a.astype(np.float64)+b.astype(np.float64))/2
    mean32 = ((a+b)*np.float32(.5)).astype(np.float64)
    inputs = dict(g1=a.astype(np.float64), g2=b.astype(np.float64), mean_FP32=mean32, mean_exact_FP64=exact)
    require(m64.size == v64.size == exact.size == 34392, 'Original parameter family only')
    beta1, beta2 = opt['betas']; lr, eps = opt['learning_rate'], opt['eps']
    require(opt['weight_decay'] == 0 and opt['max_grad_norm'] == .5 and opt['foreach'] is False, 'Original no-decay single-tensor Adam')
    c1, c2 = 1-beta1**65, 1-beta2**65
    updates, first, second, rows = {}, {}, {}, {}
    def norm(x): return float(np.linalg.norm(x))
    def cosine(x, y):
        denominator = norm(x)*norm(y)
        return None if denominator == 0 else float(np.dot(x, y))/denominator
    for name, gradient in inputs.items():
        n = norm(gradient); clip = min(1., .5/(n+1e-6))
        require(clip == 1., 'This observation has no active global clipping')
        m = beta1*m64+(1-beta1)*gradient
        v = beta2*v64+(1-beta2)*gradient*gradient
        delta = -lr*(m/c1)/(np.sqrt(v/c2)+eps)
        require(np.isfinite(delta).all(), 'Finite formula output')
        updates[name], first[name], second[name] = delta, m, v
        rows[name] = dict(raw_gradient_L2=n, clipping_scale=clip, Adam_formula_L2=norm(delta),
            cosine_formula_to_negative_its_gradient=cosine(delta, -gradient),
            historical_first_moment_term_L2=norm(beta1*m64), fresh_first_moment_term_L2=norm((1-beta1)*gradient))
    m_linear_error = float(np.max(np.abs(first['mean_exact_FP64']-(first['g1']+first['g2'])/2)))
    expected_v_difference = (1-beta2)*(inputs['g1']-inputs['g2'])**2/4
    v_difference = (second['g1']+second['g2'])/2-second['mean_exact_FP64']
    v_identity_error = float(np.max(np.abs(v_difference-expected_v_difference)))
    require(m_linear_error < 1e-15 and v_identity_error < 1e-15, 'Mean first/second moment identities')
    mean_individual = (updates['g1']+updates['g2'])/2
    comparison = dict(raw_gradient_cosine=cosine(inputs['g1'], inputs['g2']),
        Adam_formula_g1_g2_cosine=cosine(updates['g1'], updates['g2']),
        Adam_formula_g1_g2_relative_difference=norm(updates['g1']-updates['g2'])/(norm(updates['g1'])+norm(updates['g2'])),
        Adam_formula_sign_disagreements=int(np.sum(updates['g1']*updates['g2'] < 0)), parameter_coordinates=34392,
        mean_gradient_formula_vs_mean_individual_formulas_cosine=cosine(updates['mean_FP32'], mean_individual),
        mean_gradient_formula_vs_mean_individual_relative_difference=norm(updates['mean_FP32']-mean_individual)/norm(updates['mean_FP32']),
        mean_FP32_vs_exact_formula_relative_difference=norm(updates['mean_FP32']-updates['mean_exact_FP64'])/norm(updates['mean_exact_FP64']),
        first_moment_mean_identity_max_error=m_linear_error, second_moment_mean_identity_max_error=v_identity_error)
    blocks = []; offset = 0
    for name, shape in zip(NAMES, SHAPES):
        size = math.prod(shape); sl = slice(offset, offset+size)
        blocks.append(dict(name=name, start=offset, stop=offset+size,
            raw_gradient_cosine=cosine(inputs['g1'][sl], inputs['g2'][sl]),
            Adam_formula_cosine=cosine(updates['g1'][sl], updates['g2'][sl]),
            Adam_formula_norms={key: norm(value[sl]) for key, value in updates.items()},
            sign_disagreements=int(np.sum(updates['g1'][sl]*updates['g2'][sl] < 0))))
        offset += size
    # Numeric inputs only: never export hypothetical weights or update vectors.
    with (OUT/'derived_numeric_inputs_v1.npz').open('xb') as stream:
        np.savez_compressed(stream, m64=m64, v64=v64, g1=inputs['g1'], g2=inputs['g2'], mean_FP32=mean32)
    require(all(torch.equal(value, snapshots_before[name]) for name, value in bundle['head'].items()), 'Loaded head tensors never assigned')
    for i, before in enumerate(moment_before):
        require(all(torch.equal(moments[i][key], val) for key, val in zip(('exp_avg', 'exp_avg_sq', 'step'), before)), 'Saved moment/counter tensors never assigned')
    for binding in bindings:
        require(file_binding(binding['path']) == binding, 'Source containers and gradients unchanged')
    require(not any(name.split('.')[0] in ('models', 'datasets', 'trainers') for name in sys.modules), 'No parent/model/trainer construction')
    check()
    result = dict(status='NUMERIC_ADAM65_DIRECTION_READOUT_COMPLETE_NOT_EXECUTED_UPDATE',
        formula_rows=rows, comparison=comparison, blocks=blocks,
        FP64_formula_not_bitwise_GPU_prediction=True, physical_output_or_quality_evaluated=False,
        original_quality_STOP_unchanged=True, new_models=0, new_fields=0, new_AD=0,
        optimizer_instances=0, optimizer_step_calls=0, parameter_or_moment_writes=0, checkpoint_writes=0,
        new_GT_or_label_payload_reads=0, CUDA_initialized=False, automatic_extension=False, queued_actions=[],
        CPU_seconds=time.monotonic()-started, peak_RSS_bytes=psutil.Process().memory_info().peak_wset,
        bindings=[file_binding(OUT/'plan_v1.json'), file_binding(OUT/'derived_numeric_inputs_v1.npz')])
    bounded_json(OUT/'result_v1.json', result)
    print(json.dumps(dict(status=result['status'], formula_rows=rows, comparison=comparison, blocks=blocks,
                         CPU_seconds=result['CPU_seconds']), ensure_ascii=True))


if __name__ == '__main__': main()
