"""One bounded paired inference probe of correlated initial gesture noise.

This is a causal diagnostic, not a production sampler or a trained prior.  The
model was trained with independent noise; a positive screen would still need
closed-loop and broad validation before any deployment decision.
"""
import argparse
from contextlib import contextmanager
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
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch
from trace_v5_gesture_only_ode import rotations, score
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


SCREEN = BASE / 'gesture_only_low_lr_screen'
SEEDS = (1234, 5678)
KERNEL = (0.2, 0.6, 0.2)  # preselected single correlated-noise intervention


def correlate_free_gesture_noise(white):
    """Preserve N(0,1) at each frame/channel, change only temporal covariance."""
    used = white.clone()
    left, center, right = KERNEL
    for frame in range(20, 34):
        pieces = [(center, white[:, frame, :141])]
        if frame > 20:
            pieces.append((left, white[:, frame - 1, :141]))
        if frame < 33:
            pieces.append((right, white[:, frame + 1, :141]))
        variance = sum(weight * weight for weight, _ in pieces)
        used[:, frame, :141] = sum(weight * value for weight, value in pieces) / variance ** .5
    assert torch.equal(used[:, :20], white[:, :20])
    assert torch.equal(used[:, :, 141:], white[:, :, 141:])
    return used


@contextmanager
def initial_noise_scope(mode):
    original = torch.randn
    captured = {}
    count = 0

    def observed_randn(*args, **kwargs):
        nonlocal count
        value = original(*args, **kwargs)
        if count == 0:
            captured['white'] = value.detach().clone()
            used = value if mode == 'white' else correlate_free_gesture_noise(value)
            captured['used'] = used.detach().clone()
            value = used
        count += 1
        return value

    torch.randn = observed_randn
    try:
        yield captured
    finally:
        torch.randn = original
        if count != 1:
            raise RuntimeError(f'Expected exactly one initial torch.randn call, saw {count}')


def noise_j3(raw, arms):
    pose = raw[:, 20:30, :141].reshape(4, 10, 47, 3)
    return float(np.sqrt(np.mean(np.diff(pose[:, :, arms], n=3, axis=1) ** 2,
                                 dtype=np.float64)))


def seed_spread(outputs, mean, std, arms):
    first = rotations(outputs[SEEDS[0]][:, 20:30], mean, std)
    second = rotations(outputs[SEEDS[1]][:, 20:30], mean, std)
    relative = np.swapaxes(first, -1, -2) @ second
    angles = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude())
    angles = angles.reshape(4, 10, 47)
    return float(np.mean(angles[:, :, arms]))


def main(offset):
    out = BASE / f'gesture_only_correlated_noise_probe_o{offset}'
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
        raise RuntimeError('Archived candidate replay requires local CUDA')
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
    output = {'white': {}, 'correlated': {}}
    noise_rows = []
    white_replay_max_abs_diff = 0.0
    white_by_seed = {}
    for mode in ('white', 'correlated'):
        for seed in SEEDS:
            prefix = intervention(data[1], torch.from_numpy(saved[seed][offset - 1]).to(opt.device),
                                  'rolling')
            kwargs = {'audio_emb': data[0], 'person_id': data[2],
                      'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
                      'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
            torch.manual_seed(seed + offset * 100003)
            with initial_noise_scope(mode) as captured:
                with torch.inference_mode():
                    prediction = sampler.sample_with_inpaint(model, data[1].shape, kwargs,
                                                              prefix, progress=False,
                                                              device=opt.device)
            value = prediction.cpu().numpy().copy()
            if mode == 'white':
                white_replay_max_abs_diff = max(
                    white_replay_max_abs_diff,
                    float(np.max(np.abs(value - saved[seed][offset]))))
                np.testing.assert_allclose(value, saved[seed][offset], rtol=0, atol=1e-6)
            else:
                assert torch.equal(captured['white'], white_by_seed[seed])
            output[mode][seed] = value
            white = captured['white'].cpu().numpy()
            used = captured['used'].cpu().numpy()
            noise_rows.append({'mode': mode, 'seed': seed,
                'initial_arm_linear_j3_rms': noise_j3(used, arms),
                'base_white_arm_linear_j3_rms': noise_j3(white, arms),
                'expression_initial_noise_identical': bool(np.array_equal(
                    used[:, :, 141:], white[:, :, 141:]))})
            if mode == 'white':
                white_by_seed[seed] = captured['white'].clone()
            print(f'PAIRED_NOISE mode={mode} seed={seed} offset={offset}', flush=True)
    cases = []
    for mode in output:
        for seed in SEEDS:
            for chain in range(4):
                pred = output[mode][seed][chain]
                truth = target[chain]
                cases.append({'mode': mode, 'seed': seed, 'chain': chain + 1,
                    'score': score(pred, truth, mean, std, arms),
                    'gt': score(truth, truth, mean, std, arms)})
    def mean_metric(mode, name):
        return float(np.mean([case['score'][name] for case in cases if case['mode'] == mode]))
    metric_keys = ('rotation_mse_rad2', 'arm_jerk_rms_deg_per_frame3',
                   'arm_speed_rms_deg_per_frame')
    metrics = {mode: {name: mean_metric(mode, name) for name in metric_keys}
               for mode in output}
    for mode in output:
        metrics[mode]['expression_mse_normalized'] = float(np.mean([
            np.mean((output[mode][seed][:, 20:30, 141:] - target[:, 20:30, 141:]) ** 2)
            for seed in SEEDS]))
    gt_speed = float(np.mean([case['gt']['arm_speed_rms_deg_per_frame']
                              for case in cases if case['mode'] == 'white']))
    diversity = {mode: seed_spread(output[mode], mean, std, arms) for mode in output}
    expression_max_abs_diff = max(float(np.max(np.abs(
        output['white'][seed][:, :, 141:] - output['correlated'][seed][:, :, 141:])))
        for seed in SEEDS)
    pair_improved = sum(
        next(row for row in cases if row['mode'] == 'correlated' and
             row['seed'] == seed and row['chain'] == chain)['score']['arm_jerk_rms_deg_per_frame3'] <
        next(row for row in cases if row['mode'] == 'white' and
             row['seed'] == seed and row['chain'] == chain)['score']['arm_jerk_rms_deg_per_frame3']
        for seed in SEEDS for chain in range(1, 5))
    gate = {
        'jerk_mean_reduction_at_least_10pct': metrics['correlated']['arm_jerk_rms_deg_per_frame3'] <=
            .9 * metrics['white']['arm_jerk_rms_deg_per_frame3'],
        'jerk_improved_at_least_6_of_8': pair_improved >= 6,
        'rotation_mse_no_more_than_2pct_worse': metrics['correlated']['rotation_mse_rad2'] <=
            1.02 * metrics['white']['rotation_mse_rad2'],
        'speed_at_least_95pct_of_white': metrics['correlated']['arm_speed_rms_deg_per_frame'] >=
            .95 * metrics['white']['arm_speed_rms_deg_per_frame'],
        'speed_to_gt_between_0_9_and_1_2': .9 <=
            metrics['correlated']['arm_speed_rms_deg_per_frame'] / gt_speed <= 1.2,
        'two_seed_spread_at_least_95pct_of_white': diversity['correlated'] >=
            .95 * diversity['white'],
        'expression_mse_no_more_than_2pct_worse':
            metrics['correlated']['expression_mse_normalized'] <=
            1.02 * metrics['white']['expression_mse_normalized'],
    }
    result = {'status': 'BOUNDED_PAIRED_INFERENCE_NOISE_CAUSAL_PROBE_NOT_PRODUCTION',
        'scope': f'Archived offset {offset}, 4 validation chains x 2 seeds; same generated history, model, audio, RNG stream',
        'candidate_weights_sha256': file_hash(candidate_path),
        'kernel': KERNEL, 'changed': 'Only initial free gesture noise temporal covariance on frames 20:34; each frame/channel remains standard normal in distribution',
        'training_updates': 0, 'production_sampler_modified': False,
        'white_output_within_1e_6_of_archived': True,
        'white_replay_max_abs_diff': white_replay_max_abs_diff,
        'postprocessing': False,
        'metrics': metrics, 'gt_speed': gt_speed,
        'seed_spread_arm_deg': diversity, 'expression_max_abs_diff': expression_max_abs_diff,
        'jerk_improved_pair_count': pair_improved, 'gate': gate,
        'diagnostic_gate_passed': all(gate.values()),
        'noise': noise_rows, 'cases': cases,
        'limitations': [
            'The white-noise-trained model sees an out-of-distribution temporal covariance; this intervention is not a root model repair.',
            'One archived window position x four chains x two seeds is a screen, not 100-window or independent-seed validation.',
            'The next window still uses archived white-noise history, so there is no closed-loop evidence.',
            'Even a gate pass would not authorize changing production defaults or starting long training.',
        ]}
    out.mkdir()
    (out / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    np.savez_compressed(out / 'paired_outputs.npz',
                        **{f'{mode}__{seed}': output[mode][seed]
                           for mode in output for seed in SEEDS}, target=target)
    print(json.dumps({'metrics': metrics, 'gt_speed': gt_speed, 'diversity': diversity,
                      'jerk_improved_pair_count': pair_improved, 'gate': gate,
                      'diagnostic_gate_passed': all(gate.values()),
                      'expression_max_abs_diff': expression_max_abs_diff}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--offset', type=int, default=1, choices=range(1, 6))
    main(parser.parse_args().offset)
