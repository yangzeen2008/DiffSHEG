"""Exact-replay, read-only RK4 velocity-field trace for one pink-candidate window.

The saved four-chain screen fixes the previous generated window and RNG. The
trace wrapper observes model calls without changing the sampler, then verifies
that the returned tensor exactly matches the archived screen output.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from datasets.beat import BeatDataset
from diagnose_principal_jitter import rms, velocity
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch
from utils.prefix_conditioning import normalize_prefix_condition
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


SCREEN = BASE / 'gesture_only_low_lr_screen'
OFFSET, CHAIN, SEED = 1, 3, 1234


def rotations(pose, mean, std):
    axis_angle = (pose[..., :141] * std + mean).reshape(*pose.shape[:-1], 47, 3)
    return Rotation.from_rotvec(axis_angle.reshape(-1, 3)).as_matrix().reshape(
        *axis_angle.shape[:-1], 3, 3)


def score(pose, target, mean, std, arms):
    pred = rotations(pose[None, 20:30], mean, std)
    truth = rotations(target[None, 20:30], mean, std)
    delta = np.swapaxes(truth, -1, -2) @ pred
    error = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    arm_velocity = velocity(pred)[:, :, arms]
    arm_jerk = np.diff(arm_velocity, n=2, axis=1)
    return {'rotation_mse_rad2': float(np.mean(error * error)),
            'arm_jerk_rms_deg_per_frame3': rms(arm_jerk),
            'arm_speed_rms_deg_per_frame': rms(arm_velocity)}


def main(oracle_bridge=False, offset=OFFSET, chain=CHAIN, seed=SEED, steps=50):
    if oracle_bridge and steps != 50:
        raise ValueError('Oracle bridge audit is only defined for the exact 50-step replay')
    suffix = '' if (offset, chain, seed) == (OFFSET, CHAIN, SEED) else f'_o{offset}_c{chain + 1}_s{seed}'
    if steps != 50:
        suffix = f'_steps{steps}' + suffix
    out = BASE / (('gesture_only_ode_oracle_bridge' if oracle_bridge else 'gesture_only_ode_trace') + suffix)
    if out.exists():
        raise FileExistsError(f'Existing evidence must remain untouched: {out}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Exact archived CUDA replay requires a CUDA GPU')
    protocol = json.loads((SCREEN / 'protocol.json').read_text(encoding='utf-8'))
    report = json.loads((SCREEN / 'report.json').read_text(encoding='utf-8'))
    screen_source = json.loads((BASE / 'generated_history_screen/protocol.json').read_text(encoding='utf-8'))
    source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    candidate_path = SCREEN / 'screen_candidate_weights.pt'
    assert file_hash(source_path) == protocol['checkpoint_sha256']
    assert pilot.code_fingerprint() == protocol['source_code_sha256']
    source = torch.load(source_path, map_location='cpu')
    candidate = torch.load(candidate_path, map_location='cpu')
    assert candidate['status'] == 'SCREEN_CANDIDATE_NOT_PRODUCTION'
    assert candidate['source_checkpoint_sha256'] == protocol['checkpoint_sha256']
    assert candidate['config'] == source['config']
    assert all(torch.equal(value, source['encoder'][name])
               for name, value in candidate['encoder'].items()
               if not name.startswith('encoder_ges.'))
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
    assert manifest['cache_id'] == opt.motion_cache_ids['val']
    assert len(val) == 4609
    opt.fm_sample_steps = steps
    selected = screen_source['chains']['val']
    indices = [item['indices'][offset] for item in selected]
    data, cond, _ = batch([val[index] for index in indices], opt.device)
    with np.load(SCREEN / 'outputs.npz', allow_pickle=False) as archived:
        saved = archived[f'gesture_only_low_lr__{seed}']
        target = archived['target']
    np.testing.assert_array_equal(data[1].cpu().numpy(), target[offset])
    previous = torch.from_numpy(saved[offset - 1].copy()).to(opt.device)
    prefix = intervention(data[1], previous, 'rolling')
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(candidate['encoder'], strict=True)
    model.to(opt.device).eval()
    assert state_hash(model) == report['adapted_state_sha256']
    del source, candidate
    sampler = FlowMatching(opt)
    kwargs = {'audio_emb': data[0], 'person_id': data[2],
              'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
              'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
    trace = []
    calls = 0

    def observed_model(x, timesteps, **model_kwargs):
        nonlocal calls
        field = model(x, timesteps=timesteps, **model_kwargs)
        if calls % 4 == 0:
            time = float(timesteps[0].item() / 1000.0)
            assert torch.all(timesteps == timesteps[0])
            clean_estimate = x[chain] - time * field[chain]
            trace.append((time, clean_estimate[:, :141].detach().cpu().numpy().copy(),
                          x.detach().cpu().numpy().copy()))
        calls += 1
        return field

    torch.manual_seed(seed + offset * 100003)
    with torch.inference_mode():
        pred = sampler.sample_with_inpaint(observed_model, data[1].shape, kwargs,
                                           prefix, progress=False, device=opt.device)
    if calls != 4 * steps or len(trace) != steps:
        raise AssertionError((calls, len(trace)))
    exact_diff = float(np.max(np.abs(pred.cpu().numpy() - saved[offset])))
    if steps == 50 and exact_diff != 0:
        raise AssertionError(f'Not exact replay: max abs difference {exact_diff}')
    mean = np.load(Path(opt.mean_pose_path) / 'axis_angle_mean.npy')
    std = np.maximum(np.load(Path(opt.mean_pose_path) / 'axis_angle_std.npy'), .01)
    arms = [CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ARM_JOINTS]
    expected = target[offset, chain]
    rows = [{'step': index + 1, 't': time,
             **score(pose, expected, mean, std, arms)}
            for index, (time, pose, _) in enumerate(trace)]
    rows.append({'step': steps, 't': 0.0,
                 **score(pred[chain].cpu().numpy(), expected, mean, std, arms),
                 'endpoint': True})
    reference = score(expected, expected, mean, std, arms)
    oracle_rows = []
    if oracle_bridge:
        first_noise = torch.from_numpy(trace[0][2]).to(opt.device)
        conditioned = dict(kwargs)
        conditioned['y'] = normalize_prefix_condition(data[1], prefix)
        for index in (0, 24, 39, 44, 49):
            time, _, rollout_state = trace[index]
            rollout_state = torch.from_numpy(rollout_state).to(opt.device)
            oracle_state = (1.0 - time) * data[1] + time * first_noise
            oracle_state = torch.where(prefix['outpainting_mask'], rollout_state, oracle_state)
            with torch.inference_mode():
                oracle_field = model(oracle_state, timesteps=torch.full((4,), time * 1000,
                    device=opt.device), **conditioned)
                oracle_clean = oracle_state[chain] - time * oracle_field[chain]
            oracle_rows.append({'step': index + 1, 't': time,
                'rollout_clean_estimate': rows[index],
                'gt_bridge_clean_estimate': score(oracle_clean.cpu().numpy(),
                                                  expected, mean, std, arms)})
    out.mkdir()
    (out / 'report.json').write_text(json.dumps({
        'status': 'EXACT_REPLAY_READ_ONLY_ODE_TRACE',
        'scope': 'One selected validation chain/window/seed; no training or output repair',
        'chain': chain + 1, 'window_offset': offset, 'seed': seed,
        'solver': 'RK4', 'solver_steps': steps,
        'source_screen': str(SCREEN), 'source_checkpoint_sha256': protocol['checkpoint_sha256'],
        'candidate_weights_sha256': file_hash(candidate_path),
        'difference_from_archived_50_step_max_abs': exact_diff, 'model_calls': calls,
        'x0_estimate_formula': 'x_t - t * predicted_velocity; scored on generated frames 20:30 only',
        'ground_truth': reference, 'steps': rows,
        'oracle_bridge': oracle_rows,
        'limitations': ['One window and one seed only.',
                        'Early-time x0 estimates are provisional, not deployable samples.',
                        'Ground-truth prefix is not used; previous window is the archived generated output.',
                        'Oracle bridge uses the unknown GT future and is diagnostic only, not deployable.']
    }, indent=2), encoding='utf-8')
    np.savez_compressed(out / 'clean_estimates.npz',
                        times=np.asarray([time for time, _, _ in trace]),
                        gesture=np.stack([pose for _, pose, _ in trace]))
    print(json.dumps({'output': str(out / 'report.json'), 'difference_from_50': exact_diff,
                      'gt': reference, 'step_1': rows[0], 'midpoint': rows[steps // 2 - 1],
                      'late': rows[4 * steps // 5 - 1], 'penultimate': rows[-2], 'final': rows[-1],
                      'oracle_bridge': oracle_rows}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--oracle-bridge', action='store_true')
    parser.add_argument('--offset', type=int, default=OFFSET, choices=range(1, 6))
    parser.add_argument('--chain', type=int, default=CHAIN + 1, choices=range(1, 5))
    parser.add_argument('--seed', type=int, default=SEED, choices=(1234, 5678))
    parser.add_argument('--steps', type=int, default=50, choices=(50, 100))
    args = parser.parse_args()
    main(args.oracle_bridge, args.offset, args.chain - 1, args.seed, args.steps)
