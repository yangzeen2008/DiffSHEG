"""E104: fixed-output audit of the actual expression temporal loss, CPU only.

This is not a bridge-state/parameter-gradient audit and does not fit a candidate.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import types
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Import only the layout submodule; avoid initializing the BEAT data loader.
light = types.ModuleType('datasets')
light.__path__ = [str(ROOT / 'datasets')]
sys.modules['datasets'] = light
from utils.prefix_conditioning import anchor_known_prefix, future_derivative_mask
from utils.temporal_training import expression_temporal_errors

BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR = BASE / 'brow_jitter_locations_v1'
CAPTURE = BASE / 'brow_train_target_feasibility_v1'
OUT = BASE / 'expression_group_gradients_v1'
CONFIG = BASE / 'late_lr_pair_v1/config.json'
SELF = Path(__file__).resolve()
TRAINER = ROOT / 'trainers/ddpm_beat_trainer.py'
GROUPS = {'raise3': [2, 3, 4], 'down2': [0, 1], 'other46': list(range(5, 51))}
REGIONS = {'entry': (20, 23), 'interior': (23, 30), 'lookahead': (30, 34)}
NAMES = ('vel', 'acc', 'jerk')
METHODS = ('_joint_expression_temporal_loss', '_reduce_temporal_loss', '_masked_batch_mean')


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def validate(p):
    for rel, expected in {**p['source_hashes'], **p['input_hashes']}.items():
        assert digest(ROOT / rel) == expected, rel


def prepare():
    assert not OUT.exists(), 'Preserve existing evidence'
    prior = read(PRIOR / 'protocol.json')
    validate(prior)
    assert read(PRIOR / 'completion.json')['status'] == 'COMPLETE_VERIFIED_DESCRIPTIVE'
    sources = {**prior['source_hashes'], SELF.relative_to(ROOT).as_posix(): digest(SELF)}
    inputs = [PRIOR / n for n in ('protocol.json', 'completion.json', 'summary.json')]
    inputs += [CAPTURE / n for n in ('train_data.npz', 'train_rolling.npy', 'protocol.json')] + [CONFIG]
    OUT.mkdir()
    write('protocol.json', {
        'experiment': 'E104', 'type': 'descriptive fixed-output loss/gradient audit',
        'data': 'Same E100 raw outputs: all76conditionalwindows, fourchains19each; first4unconditionalwindows excluded. No reserved holdout, no new model output.',
        'groups': GROUPS, 'endpoint_regions': REGIONS, 'weights': [1000, 500, 100],
        'contract': 'Use actual AST-extracted expression loss and reducers, actual anchor and derivative mask. Fixed history=raw output first20. real_x0 prefix replaced by same history; future=GT. Exact deployed loss formula on inference outputs, NOT the actual training bridge-state distribution.',
        'decomposition': 'Each squared physical coefficient error divided by51, valid14endpoints, and76samples; preserve global denominator when splitting3/2/46channels and3/7/4endpoints. Derivatives per frame, not per second.',
        'gradients': 'Gradients of weighted expression temporal terms only, with respect to independent normalized output entries. Physical-coordinate gradient = normalized_gradient/face_std; normalized SGD physical displacement would instead be -face_std*normalized_gradient. No parameter Jacobian, FM time factor, Adam, main FM or Huber gradient included.',
        'comparators': 'Whole-GT temporal target is diagnostic only, not a proposed replacement. Report its loss and output-gradient direction vs actual history-conditioned target. Also commit/lookup support and cosine; local negative-gradient effects on commit fidelity, centered amplitude energy, mean bias, raw jerk energy in normalized and physical Euclidean coordinates.',
        'checks': 'Actual/mirror scalar and gradient parity; sum of all parts; known/gesture gradients zero; lookahead losses have exact last-order support; interior actual vs whole-GT errors equal; analytic quadratic directional finite differences on6fixed directions; zero-error target synthetic and constant bias interior null; FP32 vs FP64 tolerance.',
        'budget': 'CPU only, zero model loads/calls/parameter updates/optimizer/fitting; no candidate step or weight sweep.300sec analysis cap.',
        'limits': 'Four known trainingclips, one trajectory each. Scalar/gradient shares do not prove undertraining; normalized/physical coordinates differ. Output descent is not parameter training, rollout response, causality, or naturalness.',
        'source_hashes': sources, 'input_hashes': {x.relative_to(ROOT).as_posix(): digest(x) for x in inputs}})
    with zipfile.ZipFile(OUT / 'analysis_source.zip', 'x') as z:
        z.write(SELF, SELF.relative_to(ROOT).as_posix())
    write('status.json', {'stage': 'PREPARED'})
    print(json.dumps({'stage': 'PREPARED', 'source_count': len(sources)}))


def actual_class():
    tree = ast.parse(TRAINER.read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DDPMTrainer_beat')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert len(methods) == len(METHODS)
    node = ast.ClassDef(name='Actual', bases=[], keywords=[], body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = {'torch': torch, 'math': math, 'expression_temporal_errors': expression_temporal_errors,
          'future_derivative_mask': future_derivative_mask}
    exec(compile(module, str(TRAINER), 'exec'), ns)
    return ns['Actual']


def build(z, gt, scale, cls, config, whole_gt=False):
    mask = torch.zeros_like(z, dtype=torch.bool); mask[:, :20] = True
    condition = {'gt': z.detach(), 'outpainting_mask': mask}
    trainer = cls()
    trainer.opt = types.SimpleNamespace(**config)
    trainer.src_mask = torch.ones(z.shape[:2], dtype=z.dtype)
    trainer.fm_prefix_condition, trainer.face_std = condition, scale
    trainer.real_x0 = gt if whole_gt else torch.where(mask, z.detach(), gt)
    trainer.final_loss = z.new_zeros(())
    anchored = anchor_known_prefix(z, trainer.real_x0, condition)
    trainer._joint_expression_temporal_loss(anchored, {})
    terms = [getattr(trainer, 'loss_expression_' + n) for n in NAMES]
    errors = []
    p, t = anchored[..., 141:] * scale, trainer.real_x0[..., 141:] * scale
    for order in (1, 2, 3):
        p, t = p[:, 1:] - p[:, :-1], t[:, 1:] - t[:, :-1]
        errors.append((p-t).square())
    return trainer, terms, errors


def grad(value, z):
    return torch.autograd.grad(value, z, retain_graph=True)[0][..., 141:]


def cosine(a, b):
    a, b = a.reshape(-1), b.reshape(-1)
    denom = a.norm() * b.norm()
    return float(torch.dot(a, b) / denom) if denom > 1e-25 else None


def energy(x):
    return float(x.square().sum())


def analyze():
    start = time.perf_counter()
    p = read(OUT / 'protocol.json'); validate(p)
    assert not (OUT / 'summary.json').exists()
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    raw = np.load(CAPTURE / 'train_rolling.npy', allow_pickle=False)
    bank = np.load(CAPTURE / 'train_data.npz', allow_pickle=False)
    assert raw.shape == bank['target'].shape == (4, 20, 34, 192)
    np.testing.assert_array_equal(raw[:, 1:, :20], raw[:, :-1, 10:30])
    z = torch.tensor(raw[:, 1:].reshape(76, 34, 192), dtype=torch.float64, requires_grad=True)
    gt = torch.tensor(bank['target'][:, 1:].reshape(76, 34, 192), dtype=torch.float64)
    scale = torch.tensor(bank['face_std'], dtype=torch.float64)
    mean = torch.tensor(bank['face_mean'], dtype=torch.float64)
    assert torch.isfinite(z).all() and torch.isfinite(gt).all() and (scale > 0).all()
    cls, config = actual_class(), read(CONFIG)
    assert [config['expression_' + n + '_loss_weight'] for n in NAMES] == p['weights']
    trainer, terms, errors = build(z, gt, scale, cls, config)
    full_trainer, full_terms, full_errors = build(z, gt, scale, cls, config, True)
    gs = [grad(v, z) for v in terms]
    fs = [grad(v, z) for v in full_terms]
    total = sum(gs); full_total = sum(fs)
    parts, part_grads, per_window = {}, {}, {}
    parity = []
    for oi, (order, name, weight, err) in enumerate(zip((1, 2, 3), NAMES, p['weights'], errors)):
        valid = future_derivative_mask(trainer.src_mask, trainer.fm_prefix_condition, order=order)
        assert (valid.sum(dim=1) == 14).all()
        mirror = weight * (err[:, 20-order:] / 51).sum(dim=(1, 2)).mean() / 14
        torch.testing.assert_close(mirror, terms[oi], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(grad(mirror, z), gs[oi], rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(err[:, 23-order:], full_errors[oi][:, 23-order:], rtol=0, atol=0)
        reconstructed = z.new_zeros(())
        for group, channels in GROUPS.items():
            for region, (lo, hi) in REGIONS.items():
                key = f'{name}/{group}/{region}'
                values = weight * err[:, lo-order:hi-order, channels].sum(dim=(1, 2)) / (51 * 14)
                value = values.mean()
                parts[key] = float(value)
                per_window[key] = values.detach().numpy()
                part_grads[key] = grad(value, z)
                reconstructed = reconstructed + value
        torch.testing.assert_close(reconstructed, terms[oi], rtol=1e-12, atol=1e-12)
        parity.append({'term': name, 'value': float(terms[oi]), 'whole_gt_value': float(full_terms[oi]),
                       'mirror_error': float(abs(mirror-terms[oi])), 'gradient_cos_whole_gt': cosine(gs[oi], fs[oi])})
    torch.testing.assert_close(sum(part_grads.values()), total, rtol=1e-12, atol=1e-12)
    fullgrad = torch.autograd.grad(trainer.final_loss, z, retain_graph=True)[0]
    assert not fullgrad[:, :20].any() and not fullgrad[..., :141].any()
    region_grads = {r: sum(g for k, g in part_grads.items() if k.endswith('/'+r)) for r in REGIONS}
    commit = region_grads['entry'] + region_grads['interior']
    ahead = region_grads['lookahead']
    assert not commit[:, 30:].any()
    support = {}
    for order, name in enumerate(NAMES, 1):
        g = sum(v for k, v in part_grads.items() if k.startswith(name+'/') and k.endswith('/lookahead'))
        assert not g[:, :30-order].any()
        active = torch.nonzero(g.square().sum(dim=(0, 2)) > 0).flatten().tolist()
        assert active == list(range(30-order, 34))
        support[name] = active

    # Six reproducible numerical derivative checks; no descent/optimization step.
    generator = torch.Generator().manual_seed(104925)
    differences = []
    for group, channels in GROUPS.items():
        for lo, hi in ((20, 30), (30, 34)):
            direction = torch.zeros_like(z)
            direction[:, lo:hi, [141+c for c in channels]] = torch.randn(76, hi-lo, len(channels), generator=generator, dtype=z.dtype)
            direction /= direction.norm()
            delta = 1e-5
            plus = build(z.detach()+delta*direction, gt, scale, cls, config)[0].final_loss
            minus = build(z.detach()-delta*direction, gt, scale, cls, config)[0].final_loss
            numeric = (plus-minus)/(2*delta)
            analytic = (fullgrad*direction).sum()
            torch.testing.assert_close(numeric, analytic, rtol=2e-6, atol=2e-9)
            differences.append({'group': group, 'frames': [lo, hi], 'absolute_error': float(abs(numeric-analytic))})

    # Zero-error oracle and constant-offset null space are contract checks only.
    oracle = gt.clone(); oracle[:, :20] = z.detach()[:, :20]
    ot = build(oracle, gt, scale, cls, config)[0]
    assert float(ot.final_loss) == 0.0
    shifted = gt.clone(); shifted[:, :20] = z.detach()[:, :20]; shifted[:, 20:, 143:146] += .5
    _, _, shifted_errors = build(shifted, gt, scale, cls, config)
    for order, e in enumerate(shifted_errors, 1):
        assert float(e[:, 20:, :].max()) < 1e-26
    z32 = z.detach().float().requires_grad_()
    tr32, terms32, _ = build(z32, gt.float(), scale.float(), cls, config)
    g32 = grad(tr32.final_loss, z32).double()
    torch.testing.assert_close(g32, total, rtol=1e-4, atol=2e-7)
    for a, b in zip(terms32, terms):
        torch.testing.assert_close(a.double(), b, rtol=1e-5, atol=1e-6)

    fixed_prediction = anchor_known_prefix(z, trainer.real_x0, trainer.fm_prefix_condition)
    physical = fixed_prediction[..., 141:] * scale + mean
    truth = gt[..., 141:] * scale + mean
    group_rows, alignment = {}, {}
    selections = {'pooled': slice(None), **{str(c['start']): slice(i*19, (i+1)*19) for i, c in enumerate(read(CAPTURE/'protocol.json')['chains'])}}
    for label, rows in selections.items():
        result = {}
        for group, channels in GROUPS.items():
            values = physical[rows, 20:30, channels]
            target = truth[rows, 20:30, channels]
            centered = values - values.mean(dim=1, keepdim=True)
            centered_gt = target - target.mean(dim=1, keepdim=True)
            g, f = total[rows, :, channels], full_total[rows, :, channels]
            gc, ga = commit[rows, 20:30, channels], ahead[rows, 20:30, channels]
            raw_jerk = torch.diff(physical[rows, :, channels], n=3, dim=1)[:, 17:27]
            gt_jerk = torch.diff(truth[rows, :, channels], n=3, dim=1)[:, 17:27]
            contribution = sum(float(np.mean(v[rows])) for k, v in per_window.items() if '/'+group+'/' in k)
            result[group] = {
                'channels': len(channels), 'loss_contribution': contribution,
                'normalized_gradient_energy': energy(g), 'physical_gradient_energy': energy(g/scale[channels]),
                'normalized_free_gradient_rms': float(g[:, 20:].square().mean().sqrt()),
                'physical_free_gradient_rms': float((g[:, 20:]/scale[channels]).square().mean().sqrt()),
                'gradient_cos_whole_gt': cosine(g, f),
                'commit_vs_lookahead_gradient_cos_on_commit': cosine(gc, ga),
                'lookahead_to_commit_gradient_norm_on_commit': float(ga.norm()/gc.norm()),
                'lookahead_gradient_energy_fraction_on_commit': energy(ga)/energy(ahead[rows, :, channels]),
                'whole_vs_commit_gradient_cos_on_commit': cosine(gc+ga, gc),
                'commit_rmse': float((values-target).square().mean().sqrt()),
                'commit_mean_error_rms': float((values-target).mean(dim=1).square().mean().sqrt()),
                'within_window_amplitude_ratio': float(centered.square().mean().sqrt()/centered_gt.square().mean().sqrt()),
                'commit_jerk_ratio': float(raw_jerk.square().mean().sqrt()/gt_jerk.square().mean().sqrt())}
            metrics = {'commit_mse': (values-target).square().mean(),
                       'mean_bias_mse': (values-target).mean(dim=1).square().mean(),
                       'centered_amplitude_energy': centered.square().mean(),
                       'raw_jerk_energy': raw_jerk.square().mean()}
            al = {}
            for metric, value in metrics.items():
                gm = grad(value, z)[rows, :, channels]
                al[metric] = {'value': float(value),
                              'cosine_normalized': cosine(g, gm),
                              'cosine_physical': cosine(g/scale[channels], gm/scale[channels]),
                              'normalized_descent_directional_derivative': -float((g*gm).sum()),
                              'physical_descent_directional_derivative': -float(((g/scale[channels])*(gm/scale[channels])).sum())}
            alignment[label+'/'+group] = al
        for group, r in result.items():
            r['loss_share'] = r['loss_contribution']/sum(v['loss_contribution'] for v in result.values())
            r['normalized_gradient_energy_share'] = r['normalized_gradient_energy']/sum(v['normalized_gradient_energy'] for v in result.values())
            r['physical_gradient_energy_share'] = r['physical_gradient_energy']/sum(v['physical_gradient_energy'] for v in result.values())
        group_rows[label] = result
    region_rows = {}
    for region in REGIONS:
        g = region_grads[region]
        region_rows[region] = {'loss': sum(v for k, v in parts.items() if k.endswith('/'+region)),
                               'gradient_energy_on_commit': energy(g[:, 20:30]),
                               'gradient_energy_on_lookahead': energy(g[:, 30:])}
    per_coefficient = []
    for c in range(51):
        l = sum(w*float(e[:, 20-o:, c].mean())/51 for o, w, e in zip((1,2,3), p['weights'], errors))
        per_coefficient.append({'index': c, 'face_std': float(scale[c]), 'loss': l,
                                'normalized_gradient_energy': energy(total[..., c]),
                                'physical_gradient_energy': energy(total[..., c]/scale[c])})
    summary = {'status': 'ANALYZED', 'terms': parity, 'total_loss': float(trainer.final_loss),
               'whole_gt_total_loss': float(full_trainer.final_loss),
               'gradient_cos_whole_gt': cosine(total, full_total),
               'parts': parts, 'regions': region_rows, 'groups': group_rows,
               'metric_alignment': alignment, 'coefficient_details': per_coefficient,
               'whole_gt_diagnostic': 'Same fixed raw history; only target prefix differs. Never proposed as a new training target.',
               'gradient_scale': 'All saved primary gradients use B=76. Per-chain norms are subsets of this same gradient, not gradients renormalized to B=19.',
               'alignment_sign': 'Positive cosine -> infinitesimal negative temporal-output-gradient reduces metric in specified Euclidean coordinates. No model or candidate actually updated.',
               'seconds': time.perf_counter()-start}
    assert summary['seconds'] < 300 and not torch.cuda.is_initialized()
    validate(p)
    np.savez_compressed(OUT/'output_gradients.npz', normalized_total=total.detach().numpy(),
                        normalized_whole_gt=full_total.detach().numpy(),
                        **{f'normalized_{n}': g.detach().numpy() for n,g in zip(NAMES,gs)},
                        **{f'normalized_region_{r}':g.detach().numpy() for r,g in region_grads.items()},
                        face_std=scale.numpy(),
                        part_per_window_keys=np.asarray(list(per_window)),
                        part_per_window=np.stack(list(per_window.values())))
    write('summary.json', summary)
    verification = {'status': 'PASS', 'source_count': len(p['source_hashes']), 'conditional_windows':76,
                    'actual_method_names': METHODS, 'float64_loss_gradient_decomposition': 'PASS',
                    'whole_gt_interior_error_identity': 'PASS', 'known_and_gesture_gradient_zero':'PASS',
                    'lookahead_gradient_active_frames_by_order': support,
                    'finite_difference_six_directions': differences, 'oracle_zero_loss': True,
                    'constant_offset_interior_null': True, 'float32_gradient_max_abs_error':float((g32-total).abs().max()),
                    'float32_vs_float64':'PASS', 'source_and_input_hashes':'PASS', 'cuda_initialized':False,
                    'model_loads':0, 'model_calls':0, 'parameter_updates':0}
    write('verification.json', verification)
    write('status.json', {'stage':'ANALYZED_NUMERICS_VERIFIED'})
    print(json.dumps({'status':'PASS', 'seconds':summary['seconds'], 'groups':group_rows['pooled'],
                      'terms':parity, 'regions':region_rows}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare','analyze'))
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else analyze()
