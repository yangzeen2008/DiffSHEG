"""Read-only source/config audit with CPU synthetic contracts; no learned model.

Only this script's report is written. Core modules are inspected via AST and
selected pure functions are extracted, so imports cannot start training/GPU work.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE / 'foundation_audit_v1/training_contract.json'
CONFIGS = {
    'e9': ROOT / 'checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/local_config.json',
    'e140': ROOT / 'checkpoints/beat/beat_FM_aa_principal_v5_hand_field_preservation_gesture_only_remote_v1/local_config.json',
}
SOURCES = (
    'models/flow_matching.py', 'trainers/ddpm_beat_trainer.py',
    'utils/temporal_training.py', 'utils/prefix_conditioning.py',
    'utils/training_safety.py', 'utils/rotation_contract.py',
    'models/transformer.py', 'datasets/beat.py',
    'assets/v5_gesture_isolation_contract.py',
    'assets/v5_hand_field_preservation_offload.py',
)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def node(relative, name):
    tree = ast.parse((ROOT / relative).read_text(encoding='utf-8-sig'))
    hits = [item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef) and item.name == name]
    assert len(hits) == 1, (relative, name)
    return hits[0]


def extract(relative, names, extra=None):
    namespace = {'torch': torch, 'F': F, 'math': math, 'pjoin': os.path.join}
    namespace.update(extra or {})
    funcs = []
    for name in names:
        item = copy.deepcopy(node(relative, name))
        item.decorator_list = []
        funcs.append(item)
    tree = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *funcs], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(ROOT / relative), 'exec'), namespace)
    return namespace


def source_reference(relative, name):
    item = node(relative, name)
    return {'path': relative, 'start_line': item.lineno, 'end_line': item.end_lineno}


def statistics_audit(configs):
    rows = []
    for label, cfg in configs.items():
        configured_root = Path(cfg['mean_pose_path'])
        if not configured_root.is_absolute():
            configured_root = ROOT / configured_root
        trainer_root = ROOT / 'data/BEAT/beat_cache' / cfg['beat_cache_name'] / 'train'
        for name in ('json_mean.npy', 'json_std.npy'):
            configured = configured_root / cfg['facial_rep'] / name
            hardcoded = trainer_root / 'facial52' / name
            a, b = np.load(configured, allow_pickle=False), np.load(hardcoded, allow_pickle=False)
            np.testing.assert_array_equal(a, b)
            assert a.shape == (51,) and np.isfinite(a).all()
            if name == 'json_std.npy':
                assert (a > 0).all()
            rows.append({'model': label, 'file': name,
                'dataset_path': str(configured.resolve().relative_to(ROOT)),
                'trainer_path': str(hardcoded.resolve().relative_to(ROOT)),
                'dataset_sha256': sha(configured), 'trainer_sha256': sha(hardcoded),
                'array_equal': True, 'max_abs_difference': float(np.max(np.abs(a-b)))})
    check = extract('utils/rotation_contract.py', ['validate_checkpoint_statistics'])['validate_checkpoint_statistics']
    config = configs['e9']
    # A hypothetical facial identity difference is ignored by this function.
    # No real file or checkpoint is changed.
    synthetic = {'axis_angle_stats_id': config['axis_angle_stats_id'], 'facial_stats_id': 'old-face'}
    check(synthetic, config['axis_angle_stats_id'])
    checkpoint_keys = sorted(k for k in config if 'stat' in k or ('face' in k and 'path' in k))
    manifest_func = node('datasets/beat.py', '_motion_manifest_payload')
    payload_keys = sorted({key.value for item in ast.walk(manifest_func) if isinstance(item, ast.Dict)
                           for key in item.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)})
    assert not any('facial' in key and ('stat' in key or 'sha' in key) for key in payload_keys)
    return {'status': 'CURRENT_E9_E140_FILES_EXACT_NO_MISMATCH', 'files': rows,
        'checkpoint_statistic_keys': checkpoint_keys, 'motion_manifest_payload_keys': payload_keys,
        'synthetic_face_identity_is_not_consulted_by_checkpoint_statistics_check': True,
        'limitation': 'Future version fail-closed gap, not evidence current E9/E140 facial files are wrong. Experiment-specific protocols separately bind inputs and statistics.'}


def fm_synthetic():
    names = ['normalize_prefix_condition', 'known_frame_mask', 'prediction_frame_mask',
             'future_derivative_mask', 'anchor_known_prefix']
    prefix = extract('utils/prefix_conditioning.py', names)
    loss_fn = extract('models/flow_matching.py', ['training_losses'], prefix)['training_losses']
    shell = SimpleNamespace(prefix_condition=True)
    data = torch.linspace(-.5, .5, 2*34*6, dtype=torch.float64).reshape(2, 34, 6)
    context = data.clone(); context[0, :20] += .02
    mask = torch.zeros_like(data, dtype=torch.bool); mask[0, :20] = True
    condition = {'gt': context, 'outpainting_mask': mask}
    endpoint = torch.where(mask, context, data)
    noise = torch.cos(torch.arange(data.numel(), dtype=torch.float64)).reshape_as(data)
    pattern = torch.sin(torch.arange(data.numel(), dtype=torch.float64)*.7).reshape_as(data)
    valid = torch.ones(2, 34, dtype=torch.float64)
    prediction_mask = prefix['prediction_frame_mask'](valid, condition, free_only=True)
    assert prediction_mask.sum(1).tolist() == [14., 34.]
    derivative_counts = {}
    for order in (1, 2, 3):
        count = prefix['future_derivative_mask'](valid, condition, order=order).sum(1).tolist()
        assert count == [14., float(34-order)]
        derivative_counts[str(order)] = count
    rows = []
    for tau in (.02, .5, .9):
        parameter = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        captures = []
        def synthetic_field(x, timesteps, **kwargs):
            captures.append((x.detach().clone(), timesteps.detach().clone()))
            return noise-endpoint+parameter*pattern
        with patch.object(torch, 'randn_like', side_effect=lambda value: noise.clone()), patch.object(
                torch, 'rand', side_effect=lambda size, **kwargs: torch.full((size,), tau, dtype=torch.float64)):
            out = loss_fn(shell, synthetic_field, data, None, {'y': condition})
        assert len(captures) == 1
        torch.testing.assert_close(captures[0][0], (1-tau)*endpoint+tau*noise, atol=1e-14, rtol=0)
        torch.testing.assert_close(captures[0][1], torch.full((2,), tau*1000, dtype=torch.float64), atol=1e-14, rtol=0)
        torch.testing.assert_close(out['target'], noise-endpoint, atol=0, rtol=0)
        torch.testing.assert_close(out['pred_x0'], endpoint-tau*parameter*pattern, atol=1e-14, rtol=0)
        anchored = prefix['anchor_known_prefix'](out['pred_x0'], endpoint, condition)
        torch.testing.assert_close(anchored[mask], context[mask], atol=0, rtol=0)
        free_error = torch.where(mask, torch.zeros_like(pattern), pattern)
        x0_loss = (anchored-endpoint).square().mean()
        gradient = float(torch.autograd.grad(x0_loss, parameter)[0])
        expected = float(2*tau*tau*free_error.square().mean())
        assert abs(gradient-expected) < 1e-14
        rows.append({'tau': tau, 'model_time': tau*1000, 'main_field_mse': float(out['loss'].mean().detach()),
            'anchored_x0_quadratic_gradient': gradient, 'expected_t_squared_gradient': expected})
    assert max(r['main_field_mse'] for r in rows)-min(r['main_field_mse'] for r in rows) < 1e-14
    return {'status': 'PASS_SYNTHETIC_CPU', 'conditional_and_unconditional_free_frames': [14, 34],
        'derivative_endpoint_counts': derivative_counts, 'time_rows': rows,
        'targets': 'Data at tau=0, independent Gaussian noise at tau=1; v=noise-data; x0hat=xt-tau*vhat; model tau scaled by1000.',
        'limits': 'Synthetic algebra and local quadratic gradient only; actual SO3/Huber gradients and quality require separate evidence. No inverse-time compensation is proposed.'}


def selection_audit():
    helper = extract('utils/training_safety.py', ['validate_validation_metrics'])
    save = extract('trainers/ddpm_beat_trainer.py', ['_save_epoch_checkpoints'], helper)['_save_epoch_checkpoints']
    writes = []
    fake = SimpleNamespace(opt=SimpleNamespace(model_dir='synthetic-no-files', latest_every_e=1,
                                              num_epochs=10, save_every_e=5),
                           save=lambda *args: writes.append(Path(args[0]).name))
    best = save(fake, 0, 0, (None, .9, .6), (99999., 1., .5))
    assert set(writes) == {'mse_best.tar', 'pck_best.tar', 'latest.tar'}
    assert best == (99999., .9, .6)
    return {'status': 'SELECTION_INPUT_GAP_CONFIRMED', 'synthetic_metrics_before': {'mse': 1., 'pck': .5},
        'synthetic_metrics_after': {'mse': .9, 'pck': .6}, 'save_calls_intercepted_no_files': writes,
        'ignored_companion_fields': ['first_window_mse', 'rolling_own_history_quality', 'expression_quality',
                                     'motion_activity_and_finger_quality'],
        'mechanism': 'Generic save rule accepts only fgd/mse/pck; in prefix validation mse/pck come from GT-prefix committed20:30 rotation output. First-window metrics are logged separately.',
        'limits': 'This audits the generic trainer rule, not E9/E140 custom frozen joint acceptance or evidence that either archived checkpoint was selected incorrectly.'}


def isolation_audit():
    # The actual isolation hook suppresses frozen gradients only AFTER global
    # norm clipping. This toy reproduces that arithmetic without an optimizer.
    gesture = torch.tensor(0., requires_grad=True)
    frozen = torch.tensor(0., requires_grad=True)
    gesture.grad = torch.tensor(1.); frozen.grad = torch.tensor(100.)
    torch.nn.utils.clip_grad_norm_([gesture, frozen], .5)
    retained_with_frozen = float(gesture.grad)
    frozen.grad = None
    gesture.grad = torch.tensor(1.)
    torch.nn.utils.clip_grad_norm_([gesture], .5)
    retained_without_frozen = float(gesture.grad)
    return {'status': 'INTENDED_GLOBAL_CLIP_COUPLING_CONFIRMED',
        'toy_gesture_gradient_after_global_clip': retained_with_frozen,
        'toy_gesture_gradient_if_frozen_omitted': retained_without_frozen,
        'ratio': retained_with_frozen/retained_without_frozen,
        'limits': 'E140 explicitly preserves global clipping semantics. This is a structural optimization tradeoff, not an implementation violation or measured explanation of E140 quality.'}


def main():
    assert not torch.cuda.is_initialized(), 'CPU audit must not initialize CUDA'
    configs = {key: read(path) for key, path in CONFIGS.items()}
    source_hashes = {path: sha(ROOT/path) for path in SOURCES}
    archived = read(BASE/'hand_field_preservation_remote_v1/protocol.json')['source_hashes']
    key_sources = SOURCES[:4] + ('models/transformer.py',)
    assert all(source_hashes[path] == archived[path] for path in key_sources)
    fields = ['flow_matching','fm_solver','fm_sample_steps','fm_prefix_condition','fm_prefix_frames',
              'fm_future_lookahead_frames','fm_prefix_loss_free_only','fm_prefix_unconditional_prob',
              'fm_prefix_context_noise_std','fm_expression_condition','fm_transition_blend',
              'fm_rotation_speed_limit_deg','fm_rotation_smoothing_strength','add_vel_loss',
              'vel_loss_start','vel_loss_weight','acc_loss_weight','jerk_loss_weight','x0_rec_weight',
              'fm_joint_expression_temporal','expression_vel_loss_weight','expression_acc_loss_weight',
              'expression_jerk_loss_weight','batch_size','grad_accum_steps','lr','training_logic_version',
              'experiment_only_hand_field_preservation','axis_angle_stats_id']
    result = {'status': 'COMPLETE_NO_LEARNED_MODEL_NO_UPDATE',
        'effective_configs': {key: {field: cfg.get(field) for field in fields} for key,cfg in configs.items()},
        'config_sha256': {str(path.relative_to(ROOT)): sha(path) for path in CONFIGS.values()},
        'source_sha256': source_hashes, 'five_core_sources_match_e140_frozen_protocol': True,
        'statistics': statistics_audit(configs), 'fm_contract': fm_synthetic(),
        'generic_selection': selection_audit(), 'e140_optimizer_isolation': isolation_audit(),
        'source_references': [source_reference(path,name) for path,name in [
            ('models/flow_matching.py','training_losses'), ('models/flow_matching.py','sample_with_inpaint'),
            ('trainers/ddpm_beat_trainer.py','backward_G'), ('trainers/ddpm_beat_trainer.py','_save_epoch_checkpoints'),
            ('trainers/ddpm_beat_trainer.py','_validation_motion_metrics'), ('utils/rotation_contract.py','validate_checkpoint_statistics'),
            ('utils/temporal_training.py','expression_temporal_errors')]],
        'runtime': {'device':'cpu','learned_network_calls':0,'optimizer_updates':0,'sealed_outputs_read':False},
        'limits': ['Source/config and synthetic contract audit, not a trained-model quality result.',
                   'No new training candidate, hyperparameter choice, default change or training approval.',
                   'The t-squared result concerns a quadratic normalized x0 toy, not all production auxiliary losses.']}
    assert not torch.cuda.is_initialized()
    result['auditor_sha256'] = sha(__file__)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        assert read(OUT) == result, 'Preserve existing nonidentical audit'
    else:
        OUT.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'status':result['status'],'report':str(OUT.relative_to(ROOT)),
                      'statistics':result['statistics']['status'],'fm':result['fm_contract']['status'],
                      'selection':result['generic_selection']['status']}))


if __name__ == '__main__':
    main()
