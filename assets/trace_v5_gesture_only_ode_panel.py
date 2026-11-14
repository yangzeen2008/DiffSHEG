"""Preselected eight-window exact-replay ODE trace; no training or repair."""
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
from trace_v5_gesture_only_ode import rotations, score
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


SCREEN = BASE / 'gesture_only_low_lr_screen'
OUT = BASE / 'gesture_only_ode_panel8'
OFFSET = 1
SEEDS = (1234, 5678)


def linear_j3(value, arm_channels):
    return float(np.sqrt(np.mean(np.diff(value[20:30, arm_channels], n=3, axis=0) ** 2,
                                 dtype=np.float64)))


def main(with_diversity=False, offset=OFFSET, full_trace=False):
    if offset not in range(1, 6):
        raise ValueError('Only archived offsets 1..5 are available')
    if full_trace and with_diversity:
        raise ValueError('Full trace has its own isolated output; do not combine modes')
    suffix = '' if offset == OFFSET else f'_o{offset}'
    out = BASE / (('gesture_only_ode_fulltrace' if full_trace else
                   'gesture_only_ode_panel8_diversity' if with_diversity else
                   'gesture_only_ode_panel8') + suffix)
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
        raise RuntimeError('Archived CUDA replay requires a CUDA GPU')
    protocol = json.loads((SCREEN / 'protocol.json').read_text(encoding='utf-8'))
    report = json.loads((SCREEN / 'report.json').read_text(encoding='utf-8'))
    prior = json.loads((BASE / 'generated_history_screen/protocol.json').read_text(encoding='utf-8'))
    source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    candidate_path = SCREEN / 'screen_candidate_weights.pt'
    assert file_hash(source_path) == protocol['checkpoint_sha256']
    assert pilot.code_fingerprint() == protocol['source_code_sha256']
    source = torch.load(source_path, map_location='cpu')
    candidate = torch.load(candidate_path, map_location='cpu')
    assert candidate['status'] == 'SCREEN_CANDIDATE_NOT_PRODUCTION'
    assert candidate['config'] == source['config']
    assert candidate['source_checkpoint_sha256'] == protocol['checkpoint_sha256']
    assert all(torch.equal(value, source['encoder'][key]) for key, value in
               candidate['encoder'].items() if not key.startswith('encoder_ges.'))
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
    assert state_hash(model) == report['adapted_state_sha256']
    del source, candidate
    sampler = FlowMatching(opt)
    mean = np.load(Path(opt.mean_pose_path) / 'axis_angle_mean.npy')
    std = np.maximum(np.load(Path(opt.mean_pose_path) / 'axis_angle_std.npy'), .01)
    names = list(CANONICAL_SPINE_NECK_141_JOINTS)
    arms = [names.index(name) for name in ARM_JOINTS]
    arm_channels = [3 * joint + axis for joint in arms for axis in range(3)]
    cases = []
    traces = []
    middle_clean_by_seed = {}
    final_by_seed = {}
    selected_steps = (0, 15, 25, 35, 39, 45, 49)
    selected_arrays = {}
    for seed in SEEDS:
        prefix = intervention(data[1], torch.from_numpy(saved[seed][offset - 1]).to(opt.device),
                              'rolling')
        kwargs = {'audio_emb': data[0], 'person_id': data[2],
                  'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
                  'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
        trace = []
        calls = 0

        def observed(x, timesteps, **model_kwargs):
            nonlocal calls
            field = model(x, timesteps=timesteps, **model_kwargs)
            if calls % 4 == 0:
                time = float(timesteps[0].item() / 1000.0)
                assert torch.all(timesteps == timesteps[0])
                clean = x - time * field
                trace.append((time, x[:, :, :141].detach().cpu().numpy().copy(),
                              (time * field[:, :, :141]).detach().cpu().numpy().copy(),
                              clean[:, :, :141].detach().cpu().numpy().copy()))
            calls += 1
            return field

        torch.manual_seed(seed + offset * 100003)
        with torch.inference_mode():
            prediction = sampler.sample_with_inpaint(observed, data[1].shape, kwargs,
                                                      prefix, progress=False, device=opt.device)
        assert calls == 200 and len(trace) == 50
        np.testing.assert_array_equal(prediction.cpu().numpy(), saved[seed][offset])
        assert abs(trace[39][0] - .22) < 1e-6 and abs(trace[49][0] - .02) < 1e-6
        middle_clean_by_seed[seed] = trace[39][3].copy()
        final_by_seed[seed] = prediction.cpu().numpy()[:, :, :141].copy()
        if full_trace:
            selected_arrays[f'state__{seed}'] = np.stack([trace[i][1] for i in selected_steps])
            selected_arrays[f'correction__{seed}'] = np.stack([trace[i][2] for i in selected_steps])
            selected_arrays[f'clean__{seed}'] = np.stack([trace[i][3] for i in selected_steps])
            selected_arrays[f'final__{seed}'] = final_by_seed[seed]
        for chain in range(4):
            truth = target[chain]
            def stage(index):
                time, state, correction, clean = trace[index]
                return {'t': time,
                    'state': score(state[chain], truth, mean, std, arms),
                    'clean': score(clean[chain], truth, mean, std, arms),
                    'state_linear_j3': linear_j3(state[chain], arm_channels),
                    'correction_linear_j3': linear_j3(correction[chain], arm_channels),
                    'clean_linear_j3': linear_j3(clean[chain], arm_channels)}
            middle, late = stage(39), stage(49)
            final = score(prediction[chain].cpu().numpy(), truth, mean, std, arms)
            gt = score(truth, truth, mean, std, arms)
            case = {'seed': seed, 'chain': chain + 1, 'window_offset': offset,
                'gt': gt, 't_0_22': middle, 't_0_02': late, 'final': final,
                'clean_jerk_late_change_pct': 100 *
                    (final['arm_jerk_rms_deg_per_frame3'] /
                     middle['clean']['arm_jerk_rms_deg_per_frame3'] - 1),
                'state_jerk_late_change_pct': 100 *
                    (final['arm_jerk_rms_deg_per_frame3'] /
                     middle['state']['arm_jerk_rms_deg_per_frame3'] - 1),
                'final_jerk_ratio_gt': final['arm_jerk_rms_deg_per_frame3'] /
                                       gt['arm_jerk_rms_deg_per_frame3']}
            if full_trace:
                case['stages'] = [stage(index) for index in range(50)]
            cases.append(case)
        traces.append({'seed': seed, 'model_calls': calls,
                       'max_abs_replay_difference': 0.0})
        print(f'EXACT_REPLAY seed={seed} chains=4', flush=True)
    clean_changes = np.asarray([case['clean_jerk_late_change_pct'] for case in cases])
    state_changes = np.asarray([case['state_jerk_late_change_pct'] for case in cases])
    ratios = np.asarray([case['final_jerk_ratio_gt'] for case in cases])
    summary = {'case_count': len(cases),
        'clean_jerk_late_rise_count': int(np.count_nonzero(clean_changes > 0)),
        'state_jerk_late_rise_count': int(np.count_nonzero(state_changes > 0)),
        'final_jerk_above_gt_count': int(np.count_nonzero(ratios > 1)),
        'median_clean_jerk_late_change_pct': float(np.median(clean_changes)),
        'median_state_jerk_late_change_pct': float(np.median(state_changes)),
        'median_final_jerk_ratio_gt': float(np.median(ratios))}
    if with_diversity:
        def spread(by_seed):
            first = rotations(by_seed[SEEDS[0]][:, 20:30], mean, std)
            second = rotations(by_seed[SEEDS[1]][:, 20:30], mean, std)
            relative = np.swapaxes(first, -1, -2) @ second
            from scipy.spatial.transform import Rotation
            angles = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude())
            angles = angles.reshape(4, 10, 47)
            return {'all_joint_mean_deg': float(np.mean(angles)),
                    'arm_mean_deg': float(np.mean(angles[:, :, arms])),
                    'arm_by_chain_mean_deg': np.mean(angles[:, :, arms], axis=(1, 2)).tolist()}
        summary['seed_diversity_mid_clean'] = spread(middle_clean_by_seed)
        summary['seed_diversity_final'] = spread(final_by_seed)
    out.mkdir()
    (out / 'report.json').write_text(json.dumps({
        'status': ('EIGHT_WINDOW_EXACT_REPLAY_FULL_FREE_STATE_TRACE' if full_trace else
                   'EIGHT_WINDOW_EXACT_REPLAY_READ_ONLY_ODE_TRACE'),
        'selection': f'All 4 validation chains at archived window offset {offset} and seeds 1234/5678',
        'source_screen': str(SCREEN), 'source_checkpoint_sha256': protocol['checkpoint_sha256'],
        'candidate_weights_sha256': file_hash(candidate_path), 'solver': 'RK4/50',
        'postprocessing': False, 'training_updates': 0,
        'scoring': ('SO(3) arm jerk within committed frames [20,30); actual state and provisional x0hat at every RK4 k1' if full_trace else
                    'SO(3) arm jerk within committed frames [20,30); state and x0hat at t=.22/.02'),
        'linear_decomposition': 'Normalized-axis-angle third differences are an algebraic diagnostic, not SO(3) physical jerk',
        'replays': traces, 'summary': summary, 'cases': cases,
        'limitations': ['Eight short-screen windows, not full100 or perceptual assessment.',
                        'GT jerk varies; late rise is not automatically a quality failure.',
                        'No causal claim about training distribution or unique root cause.']
    }, indent=2), encoding='utf-8')
    if with_diversity:
        np.savez_compressed(out / 'paired_stage_outputs.npz',
                            **{f'middle_clean__{seed}': middle_clean_by_seed[seed]
                               for seed in SEEDS},
                            **{f'final__{seed}': final_by_seed[seed]
                               for seed in SEEDS})
    if full_trace:
        np.savez_compressed(out / 'selected_states.npz',
                            selected_steps=np.asarray(selected_steps),
                            times=np.asarray([trace[i][0] for i in selected_steps]),
                            target=target,
                            **selected_arrays)
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-diversity', action='store_true')
    parser.add_argument('--full-trace', action='store_true')
    parser.add_argument('--offset', type=int, default=OFFSET, choices=range(1, 6))
    args = parser.parse_args()
    main(args.with_diversity, args.offset, args.full_trace)
