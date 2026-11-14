"""Exact-replay, read-only low-t field audit on free and GT bridge states."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from datasets.beat import BeatDataset
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch
from trace_v5_gesture_only_ode import score
from utils.prefix_conditioning import normalize_prefix_condition
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


SCREEN = BASE / 'gesture_only_low_lr_screen'
SEEDS = (1234, 5678)
STEPS = (25, 39, 45, 49)  # t=.50, .22, .10, .02 (zero-based RK4 k1)


def rms(value):
    return float(np.sqrt(np.mean(np.square(value), dtype=np.float64)))


def main(offset, gt_prefix_control=False):
    suffix = '_gtprefixcontrol' if gt_prefix_control else ''
    out = BASE / f'gesture_only_bridge_free_low_t_o{offset}{suffix}'
    if out.exists():
        raise FileExistsError(f'Preserve existing evidence: {out}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Exact archived replay requires a CUDA GPU')
    protocol = json.loads((SCREEN / 'protocol.json').read_text(encoding='utf-8'))
    screen = json.loads((SCREEN / 'report.json').read_text(encoding='utf-8'))
    prior = json.loads((BASE / 'generated_history_screen/protocol.json').read_text(encoding='utf-8'))
    source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    candidate_path = SCREEN / 'screen_candidate_weights.pt'
    assert file_hash(source_path) == protocol['checkpoint_sha256']
    assert pilot.code_fingerprint() == protocol['source_code_sha256']
    source = torch.load(source_path, map_location='cpu')
    candidate = torch.load(candidate_path, map_location='cpu')
    assert candidate['status'] == 'SCREEN_CANDIDATE_NOT_PRODUCTION'
    assert candidate['source_checkpoint_sha256'] == protocol['checkpoint_sha256']
    assert candidate['config'] == source['config']
    validate_training_logic_checkpoint(candidate['config'])
    opt = SimpleNamespace(**candidate['config'])
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
    opt.mean_pose_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train') + '/'
    opt.val_data_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'val') + '/'
    opt.new_cache = opt.rebuild_motion_cache = False
    assert (opt.fm_solver, opt.fm_sample_steps, opt.n_poses) == ('rk4', 50, 34)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    val = BeatDataset(opt, 'val', build_cache=False)
    val_root = Path(opt.val_data_path)
    assert validate_axis_angle_stats(val_root) == opt.axis_angle_stats_id
    manifest = json.loads((val_root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
    assert manifest['cache_id'] == opt.motion_cache_ids['val'] and len(val) == 4609
    indices = [chain['indices'][offset] for chain in prior['chains']['val']]
    data, cond, _ = batch([val[index] for index in indices], opt.device)
    with np.load(SCREEN / 'outputs.npz', allow_pickle=False) as archived:
        saved = {seed: archived[f'gesture_only_low_lr__{seed}'].copy() for seed in SEEDS}
        target = archived['target'][offset].copy()
    np.testing.assert_array_equal(data[1].cpu().numpy(), target)
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(candidate['encoder'], strict=True)
    model.to(opt.device).eval()
    assert state_hash(model) == screen['adapted_state_sha256']
    del source, candidate
    sampler = FlowMatching(opt)
    mean = np.load(Path(opt.mean_pose_path) / 'axis_angle_mean.npy')
    std = np.maximum(np.load(Path(opt.mean_pose_path) / 'axis_angle_std.npy'), .01)
    arms = [CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ARM_JOINTS]
    rows = []
    replays = []
    for seed in SEEDS:
        prefix = intervention(data[1], torch.from_numpy(saved[seed][offset - 1]).to(opt.device),
                              'rolling')
        kwargs = {'audio_emb': data[0], 'person_id': data[2],
                  'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
                  'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
        conditioned = dict(kwargs)
        conditioned['y'] = normalize_prefix_condition(data[1], prefix)
        if gt_prefix_control:
            true_prefix = intervention(data[1], data[1], 'gt_both')
            true_conditioned = dict(kwargs)
            true_conditioned['y'] = normalize_prefix_condition(data[1], true_prefix)
        selected = {}
        initial = None
        calls = 0

        def observed(x, timesteps, **model_kwargs):
            nonlocal calls, initial
            field = model(x, timesteps=timesteps, **model_kwargs)
            if calls == 0:
                initial = x.detach().clone()
            if calls % 4 == 0 and calls // 4 in STEPS:
                index = calls // 4
                time = float(timesteps[0].item() / 1000)
                assert torch.all(timesteps == timesteps[0])
                selected[index] = (time, x.detach().clone(), field.detach().clone())
            calls += 1
            return field

        torch.manual_seed(seed + offset * 100003)
        with torch.inference_mode():
            prediction = sampler.sample_with_inpaint(observed, data[1].shape, kwargs,
                                                      prefix, progress=False, device=opt.device)
        assert calls == 200 and set(selected) == set(STEPS)
        np.testing.assert_array_equal(prediction.cpu().numpy(), saved[seed][offset])
        replays.append({'seed': seed, 'model_calls': calls, 'archived_max_abs_diff': 0.0})
        free_mask = ~prefix['outpainting_mask']
        gesture_mask = free_mask[..., :141]
        assert bool(torch.all(gesture_mask[:, 20:30]))
        for index in STEPS:
            t, free_state, free_field = selected[index]
            assert abs(t - (1 - index / 50)) < 1e-6
            # Unknown-region x1 is the actual first sampled noise.  Known-region
            # states are copied from the replay so both evaluations have exactly
            # the same generated-history conditioning and inpaint trajectory.
            bridge_state = (1 - t) * data[1] + t * initial
            bridge_state = torch.where(free_mask, bridge_state, free_state)
            with torch.inference_mode():
                bridge_field = model(bridge_state,
                    timesteps=torch.full((4,), t * 1000, device=opt.device), **conditioned)
                if gt_prefix_control:
                    true_bridge_state = (1 - t) * data[1] + t * initial
                    true_bridge_field = model(true_bridge_state,
                        timesteps=torch.full((4,), t * 1000, device=opt.device),
                        **true_conditioned)
            bridge_target = initial - data[1]
            free_clean = free_state - t * free_field
            bridge_clean = bridge_state - t * bridge_field
            if gt_prefix_control:
                true_bridge_clean = true_bridge_state - t * true_bridge_field
            for chain in range(4):
                expected = target[chain]
                free_score = score(free_clean[chain].cpu().numpy(), expected, mean, std, arms)
                bridge_score = score(bridge_clean[chain].cpu().numpy(), expected, mean, std, arms)
                selector = gesture_mask[chain, 20:30]
                residual = (bridge_field[chain, 20:30, :141] -
                            bridge_target[chain, 20:30, :141])[selector].cpu().numpy()
                state_gap = (free_state[chain, 20:30, :141] -
                             bridge_state[chain, 20:30, :141])[selector].cpu().numpy()
                field_gap = (free_field[chain, 20:30, :141] -
                             bridge_field[chain, 20:30, :141])[selector].cpu().numpy()
                row = {'offset': offset, 'seed': seed, 'chain': chain + 1,
                    'step': index + 1, 't': t,
                    'bridge_field_target_error_rms_normalized': rms(residual),
                    'free_to_bridge_state_gap_rms_normalized': rms(state_gap),
                    'free_to_bridge_field_gap_rms_normalized': rms(field_gap),
                    'free_clean': free_score, 'gt_bridge_clean': bridge_score}
                if gt_prefix_control:
                    true_residual = (true_bridge_field[chain, 20:30, :141] -
                        bridge_target[chain, 20:30, :141])[selector].cpu().numpy()
                    row['true_prefix_bridge_field_target_error_rms_normalized'] = rms(true_residual)
                    row['true_prefix_bridge_clean'] = score(
                        true_bridge_clean[chain].cpu().numpy(), expected, mean, std, arms)
                rows.append(row)
        print(f'EXACT_REPLAY offset={offset} seed={seed} chains=4', flush=True)
    result = {'status': 'EXACT_REPLAY_READ_ONLY_BRIDGE_FREE_FIELD_AUDIT',
        'scope': f'Archived offset {offset}, 4 validation chains x 2 seeds, committed [20,30)',
        'source_checkpoint_sha256': protocol['checkpoint_sha256'],
        'candidate_weights_sha256': file_hash(candidate_path),
        'solver': 'RK4/50', 'postprocessing': False, 'training_updates': 0,
        'true_gt_prefix_control': gt_prefix_control,
        'replays': replays, 'cases': rows,
        'limitations': [
            'GT bridge injects unknown future and is a teacher-forced diagnostic, not an inference baseline.',
            'Low-t bridge clean error tends to zero algebraically; compare bridge field residual, not only clean pose error.',
            'Free-to-bridge difference includes legitimate motion diversity; it is not by itself OOD or a model error.',
            'Only fixed archived histories and same noise; no candidate repair or closed-loop intervention.',
        ]}
    out.mkdir()
    (out / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'offset': offset, 'replays': replays,
        'by_t': {str(1-index/50): {
            'bridge_field_error': float(np.mean([r['bridge_field_target_error_rms_normalized']
                                                for r in rows if r['step'] == index + 1])),
            'free_to_bridge_state_gap': float(np.mean([r['free_to_bridge_state_gap_rms_normalized']
                                                       for r in rows if r['step'] == index + 1])),
            'free_jerk': float(np.mean([r['free_clean']['arm_jerk_rms_deg_per_frame3']
                                        for r in rows if r['step'] == index + 1])),
            'bridge_jerk': float(np.mean([r['gt_bridge_clean']['arm_jerk_rms_deg_per_frame3']
                                          for r in rows if r['step'] == index + 1])),
            **({'true_prefix_bridge_field_error': float(np.mean([
                r['true_prefix_bridge_field_target_error_rms_normalized']
                for r in rows if r['step'] == index + 1])),
                'true_prefix_bridge_jerk': float(np.mean([
                r['true_prefix_bridge_clean']['arm_jerk_rms_deg_per_frame3']
                for r in rows if r['step'] == index + 1]))}
               if gt_prefix_control else {})}
            for index in STEPS}}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--offset', type=int, default=1, choices=range(1, 6))
    parser.add_argument('--gt-prefix-control', action='store_true')
    args = parser.parse_args()
    main(args.offset, args.gt_prefix_control)
