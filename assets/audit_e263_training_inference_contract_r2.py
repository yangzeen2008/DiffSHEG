"""Bounded CPU audit of existing production prefix/loss contracts; no model."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NS = ROOT / 'logs/e263_training_inference_contract_20261013_r2'
DESIGN = 'logs/e262_open_val_residuals_20261013/next_training_inference_contract_design_v1.json'


def require(value, message):
    if not value:
        raise RuntimeError(message)


def binding(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    raw = path.read_bytes()
    return dict(path=path.relative_to(ROOT).as_posix(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def verify(row):
    require(binding(row['path']) == row, 'Changed bound material: ' + row['path'])


def save(name, value):
    path = NS / name
    require(not path.exists(), 'Do not overwrite frozen evidence')
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf8')


def prepare():
    require(not NS.exists(), 'New namespace only')
    d = json.loads((ROOT / DESIGN).read_bytes())
    require(d['training_admission'] == 'NO_GO' and not d['training_authorized'], 'Original authority boundary')
    rows = [x['binding'] for x in d['source_snapshots']] + [d['config_snapshot']['binding'], d['fixed_train_bank_binding']]
    for row in rows:
        verify(row)
    # Old evidence remains frozen. No prediction arrays are consumed by this audit.
    protected = [binding(p) for p in sorted((ROOT / 'logs/e262_open_val_residuals_20261013').iterdir()) if p.is_file()]
    protected.append(binding('article/thesis_draft.md'))
    extras = ['utils/temporal_training.py', 'utils/cache_versions.py', 'utils/training_safety.py',
              'datasets/beat_bvh_layout.py', 'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/data_card.json',
              'bvh_output/root_motion_validation/development_condition_bank_cpu_v1/bank/completion.json', DESIGN,
              'assets/audit_e263_training_inference_contract_r2.py']
    rows += [binding(p) for p in extras]
    NS.mkdir()
    save('protocol_v1.json', dict(status='FROZEN_CPU_SOURCE_AND_REAL_PREFIX_FUNCTION_AUDIT', materials=rows,
        protected=protected, target_shape=[4, 16, 34, 192], seed=263123, observed_seconds_budget=90,
        observed_rss_budget_bytes=2 << 30, numerical_roundtrip_atol=1e-6, derivative_orders=[1, 2, 3],
        cpu_only=True, model_calls=0, cuda_calls=0, optimizer_updates=0, checkpoint_deserialization=False,
        train_bank_only=True, val_tuning=False, no_mock_model=True, independent_review=False,
        training_authorized=False, training_admission='NO_GO', OS_hard_limit_claim=False))
    print('FROZEN_E263_CPU_CONTRACT_AUDIT')


def source_evidence(path, function, qualifier=None):
    raw = (ROOT / path).read_text(encoding='utf8')
    tree = ast.parse(raw)
    candidates = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == function]
    if path == 'trainers/ddpm_beat_trainer.py':
        qualifier = 'DDPMTrainer_beat'
    if qualifier:
        owner = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == qualifier)
        candidates = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == function]
    require(len(candidates) == 1, 'Unambiguous source evidence: ' + function)
    node = candidates[0]
    return dict(path=path, function=function, first_line=node.lineno, last_line=node.end_lineno,
                source=ast.get_source_segment(raw, node))


def audit():
    begin = time.monotonic()
    p = json.loads((NS / 'protocol_v1.json').read_bytes())
    for row in p['materials'] + p['protected']:
        verify(row)
    # Import real production tensor functions, but never construct a network or optimizer.
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    import psutil
    # Load the real layout leaf without datasets.__init__ and its heavy imports.
    import types, importlib.util
    package = types.ModuleType('datasets')
    package.__path__ = [str(ROOT / 'datasets')]
    sys.modules['datasets'] = package
    spec = importlib.util.spec_from_file_location('datasets.beat_bvh_layout', ROOT / 'datasets/beat_bvh_layout.py')
    leaf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = leaf
    spec.loader.exec_module(leaf)
    from utils.prefix_conditioning import (validate_prefix_configuration, make_training_prefix_condition,
        normalize_prefix_condition, prediction_frame_mask, future_derivative_mask, anchor_known_prefix)
    from utils.temporal_training import temporal_frame_weights
    from utils.rotation_contract import validate_axis_angle_stats
    from utils.cache_versions import MOTION_STD_FLOOR
    torch.set_num_threads(1)
    peak = 0

    def budget():
        nonlocal peak
        peak = max(peak, psutil.Process().memory_info().rss)
        require(time.monotonic() - begin < p['observed_seconds_budget'], 'Observed CPU time budget')
        require(peak < p['observed_rss_budget_bytes'], 'Observed CPU RSS budget')

    d = json.loads((ROOT / DESIGN).read_bytes())
    config = json.loads((ROOT / d['config_snapshot']['binding']['path']).read_bytes())
    with np.load(ROOT / d['fixed_train_bank_binding']['path'], allow_pickle=False) as z:
        arrays = {key: z[key].copy() for key in z.files}
    require(list(arrays['target'].shape) == p['target_shape'], 'Original 64 train windows')
    validate_prefix_configuration(enabled=config['fm_prefix_condition'], n_poses=config['n_poses'], stride=config['stride'],
        prefix_frames=config['fm_prefix_frames'], free_only=config['fm_prefix_loss_free_only'],
        unconditional_probability=config['fm_prefix_unconditional_prob'], context_noise_std=config['fm_prefix_context_noise_std'],
        eval_unconditional_samples=config['fm_eval_unconditional_samples'], training=True, no_fgd=config['no_fgd'],
        lookahead_frames=config['fm_future_lookahead_frames'])
    require(config['n_poses'] == 34 and config['fm_prefix_frames'] == 20 and config['stride'] == 10
        and config['fm_future_lookahead_frames'] == 4 and config['fm_prefix_unconditional_prob'] == .2
        and config['fm_prefix_context_noise_std'] == .02 and config['fm_expression_condition'] == 'x0', 'Fixed original config')
    shape_checks = {}
    for key, shape in [('mel', (4,16,34,128)), ('hubert',(4,16,34,1024)), ('speaker',(4,16,1)), ('target_joined',(4,184,192))]:
        require(arrays[key].shape == shape and np.isfinite(arrays[key]).all(), 'Finite actual shape: ' + key)
        shape_checks[key] = dict(shape=list(shape), dtype=str(arrays[key].dtype))
    require(np.array_equal(arrays['speaker'][:,:,0], np.broadcast_to(np.arange(4)[:,None], (4,16))), 'Four original speaker IDs')
    overlap_checks = []
    for wi in range(16):
        require(np.array_equal(arrays['target'][:,wi], arrays['target_joined'][:,wi*10:wi*10+34]), 'Train target global alignment')
        if wi:
            require(np.array_equal(arrays['target'][:,wi,:24], arrays['target'][:,wi-1,10:]), '24-frame adjacent overlap')
            overlap_checks.append(dict(window=wi, equal=True))
    stats_path = config['mean_pose_path']
    require(validate_axis_angle_stats(ROOT / stats_path) == config['axis_angle_stats_id'], 'Checkpoint config AA stats ID')
    stats_checks = []
    for field, filename, floor in [('aa_mean','axis_angle_mean.npy',False), ('aa_std','axis_angle_std.npy',True),
        ('face_mean','facial52/json_mean.npy',False), ('face_std','facial52/json_std.npy',False)]:
        official = np.load(ROOT / stats_path / filename, allow_pickle=False)
        expected = np.maximum(official, MOTION_STD_FLOOR) if floor else official
        require(np.array_equal(arrays[field], expected.astype(np.float32)), 'Actual train stats vs bank: ' + field)
        stats_checks.append(dict(field=field, binding=binding(Path(stats_path)/filename), bitwise_float32=True, floor=floor))
    aa_reconstructed = arrays['target_joined'][...,:141].astype(np.float64)*arrays['aa_std']+arrays['aa_mean']
    face_reconstructed = arrays['target_joined'][...,141:].astype(np.float64)*arrays['face_std']+arrays['face_mean']
    errors = {'aa':float(np.max(np.abs(aa_reconstructed-arrays['raw_gt_axis_angle']))),
              'face':float(np.max(np.abs(face_reconstructed-arrays['raw_gt_face'])))}
    require(max(errors.values()) < p['numerical_roundtrip_atol'], 'Physical normalization roundtrip')
    x = torch.from_numpy(arrays['target'].reshape(64,34,192))
    valid = torch.ones(64,34)
    supports = []
    contexts = {}
    for name, prob in [('cold',1.), ('GT_known20',0.), ('training_mixture',.2)]:
        torch.random.default_generator.manual_seed(p['seed'])
        cond = make_training_prefix_condition(x, prefix_frames=20, unconditional_probability=prob, context_noise_std=.02)
        contexts[name] = cond
        known = cond['outpainting_mask'].all(-1)
        conditional = known[:,0]
        require(torch.equal(known[:,20:],torch.zeros_like(known[:,20:])), 'No known future labels')
        require(torch.equal(cond['gt'][:,20:],x[:,20:]), 'Future labels unmodified')
        visible = torch.where(cond['outpainting_mask'],cond['gt'],torch.zeros_like(x))
        require(torch.count_nonzero(visible[:,20:]).item()==0, 'No visible future GT context')
        mask = prediction_frame_mask(valid,cond,free_only=True)
        require(torch.equal(mask.sum(1),torch.where(conditional,14.,34.)), '14 or34 supervised frames')
        derivatives = {}
        weighted = {}
        for order in p['derivative_orders']:
            actual = future_derivative_mask(valid,cond,order=order)
            expected = (~known[:,order:]).float()
            require(torch.equal(actual,expected), 'Independent endpoint support equality')
            require(torch.equal(actual.sum(1),torch.where(conditional,14.,float(34-order))), 'Derivative supports')
            derivatives[str(order)] = dict(cold_count=34-order, conditional_count=14,
                first_conditional_stencil_start=20-order, last_endpoint=33,
                all64_masks_verified=True, boundary_crossing_count=order)
            weights=temporal_frame_weights(34-order,free_tail_frames=config['temporal_free_tail_frames'],
                free_tail_weight=config['temporal_free_tail_weight'], boundary_prefix_frames=config['temporal_boundary_prefix_frames'],
                boundary_radius=config['temporal_boundary_radius'], boundary_weight=config['temporal_boundary_weight'],
                derivative_order=order,device='cpu',dtype=torch.float32)
            conditional_weights=weights[20-order:]
            require(conditional_weights.numel()==14 and torch.equal(conditional_weights[:3],torch.full((3,),8.))
                    and torch.equal(conditional_weights[3:],torch.full((11,),2.)), 'Original conditional weighted support')
            weighted[str(order)] = dict(commit_weight_sum=float(conditional_weights[:10].sum()),
                lookahead_weight_sum=float(conditional_weights[10:].sum()), total=float(conditional_weights.sum()),
                lookahead_share=float(conditional_weights[10:].sum()/conditional_weights.sum()))
        # Actual production anchoring Jacobian, explicitly a tensor utility result,
        # never a stand-in for real network parameter gradients.
        pred=x.clone().requires_grad_(True)
        anchored=anchor_known_prefix(pred,x,cond)
        grad=torch.autograd.grad(anchored.sum(),pred)[0]
        require(torch.equal(grad,(~cond['outpainting_mask']).float()), 'Known anchor zero / free anchor identity Jacobian')
        noise_delta=cond['gt'][conditional,:20]-x[conditional,:20]
        supports.append(dict(mode=name, actual_conditional_rows=int(conditional.sum()), actual_cold_rows=int((~conditional).sum()),
            frame_counts=mask.sum(1).tolist(), derivatives=derivatives, weighted=weighted,
            context_noise_RMS=float(noise_delta.square().mean().sqrt()) if noise_delta.numel() else None,
            anchor_Jacobian_exact=True, production_network_parameter_gradients_measured=False))
        budget()
    # Training no-prefix 'gt' contains labels, but model-visible context is all zero.
    cold_inference=normalize_prefix_condition(x,None)
    cold_training=contexts['cold']
    require(torch.equal(torch.where(cold_training['outpainting_mask'],cold_training['gt'],torch.zeros_like(x)),cold_inference['gt']), 'Cold model-visible prefix equality')
    require(torch.equal(cold_training['outpainting_mask'],cold_inference['outpainting_mask']), 'Cold masks identical')
    evidence=[source_evidence(*row) for row in [
        ('models/flow_matching.py','training_losses'), ('models/flow_matching.py','sample_with_inpaint'),
        ('models/transformer.py','forward','UniDiffuser'), ('models/transformer.py','_forward_impl','UniDiffuser'),
        ('trainers/ddpm_beat_trainer.py','forward'), ('trainers/ddpm_beat_trainer.py','backward_G'),
        ('trainers/ddpm_beat_trainer.py','update'), ('trainers/ddpm_beat_trainer.py','_masked_batch_mean')]]
    # Source review locates, rather than executes, the full training objective.
    save('source_evidence_v1.json',evidence)
    expected_frames=.2*34+.8*14
    require(abs(expected_frames-18.)<1e-12, 'Analytic marginal expected free frame count')
    findings=[
        dict(id='C1',status='CONSISTENT_SOURCE',finding='Linear data-to-noise target noise-data; negative RK4 time direction noise-to-data; time scale1000 matches.'),
        dict(id='C2',status='PASS_REAL_PREFIX_FUNCTIONS',finding='Cold model-visible prefix zero with all-false mask; GT-known rows expose20, supervise14; orders1/2/3 include boundary stencils.'),
        dict(id='C3',status='DISTRIBUTION_GAP_NOT_ROOT_CAUSE',finding='Original training uses80% GT-known context with0.02 normalized noise,20% cold rows; inference chain uses one cold and15 own-history windows. These are different sampling distributions, not a coding error.'),
        dict(id='C4',status='OBJECTIVE_SUPPORT_DIFFERENCE_NOT_BUG',finding='Training free loss supervises20:34 (14); recurrence submits20:30 (10) and carries10:30; lookahead30:34 discarded, but may influence predictions. Cold first commit0:30 while training cold supervises0:34.'),
        dict(id='C5',status='INTENTIONAL_SOURCE_STOP_GRADIENT',finding='Gesture condition is clean expression reconstructed then detached; gesture-only loss must not demand nonzero expression-branch gradients. Joint loss must audit branch-specific coverage.'),
        dict(id='C6',status='REQUIRES_REAL_STATE_AUDIT',finding='No optimizer step does not prevent train-mode BN running-buffer updates. Eval/train mode and RNG/buffer restoration must be explicit for real zero-update replay.'),
        dict(id='C7',status='FULL_TRAINER_INPUT_INCOMPLETE',finding='Current fixed bank lacks sem and other original9-field entries. Config sem_rep=sem and x0 loss multiplies by in_sem+1; do not silently zero it or call a partial-loss probe full trainer objective.')]
    require('sem' not in arrays and config['sem_rep']=='sem', 'Known full-loss input gap')
    require(not any(n.startswith('models.') for n in sys.modules), 'No learned model import')
    for row in p['materials']+p['protected']:
        verify(row)
    for row in stats_checks:
        verify(row['binding'])
    budget()
    summary=dict(status='PASS_CPU_TRAINING_INFERENCE_CONTRACT_AUDIT_WITH_EXPLICIT_GAPS', protocol_binding=binding(NS/'protocol_v1.json'),
        production_utility_modules=['utils.prefix_conditioning','utils.temporal_training','utils.rotation_contract'],
        target_windows=64, actual_shapes=shape_checks, overlap_checks=overlap_checks, stats_checks=stats_checks,
        physical_roundtrip_max_abs=errors, support_checks=supports, findings=findings, expected_training_free_frames=expected_frames,
        conditional_plain_lookahead_frame_share=4/14, inference_chain_cold_fraction=1/16,
        training_cold_probability=.2, per_sample_normalization='equal rows after each row free-frame normalization',
        learned_network_forward_calls=0, learned_network_parameter_gradients_measured=False,
        tensor_utility_autograd_only=True, optimizer_updates=0, cuda_calls=0, checkpoint_deserialization=False,
        sealed_generated_outputs_read=False, quality='NOT_EVALUATED', default_solver='RK4/50', gradient_scientific_completion='0/2 unchanged',
        elapsed_seconds=time.monotonic()-begin, peak_observed_RSS_bytes=peak, OS_hard_limit_claim=False,
        independent_review=False, training_authorized=False, training_admission='NO_GO')
    save('audit_v1.json',summary)
    print(json.dumps({k:summary[k] for k in ['status','target_windows','physical_roundtrip_max_abs','elapsed_seconds','peak_observed_RSS_bytes']},ensure_ascii=False))


if __name__=='__main__':
    require(len(sys.argv)==2 and sys.argv[1] in ('--prepare','--audit'),'Use --prepare or --audit')
    prepare() if sys.argv[1]=='--prepare' else audit()
