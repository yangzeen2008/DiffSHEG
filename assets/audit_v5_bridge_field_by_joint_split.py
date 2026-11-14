"""Read-only GT-bridge field residual by joint and split for E4/pink models.

No ODE sampling, parameter updates, optimizer construction, or checkpoint writes.
All samples use exact GT prefix and independently seeded Gaussian bridge noise.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from analyze_full_validation_transitions import CANONICAL_SPINE_NECK_141_JOINTS
from datasets.beat import BeatDataset
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch, choose_chains
from utils.prefix_conditioning import normalize_prefix_condition
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


SCREEN = BASE / 'gesture_only_low_lr_screen'
OUT = BASE / 'gesture_only_bridge_field_by_joint_split_noise_floor'
TRAIN_STARTS = (300, 3000, 12000, 22000)
SEEDS = (1234, 5678)
TIMES = (.5, .22, .1, .02)
NAMES = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
GROUPS = {
    'all_47': tuple(range(47)),
    'shoulder': tuple(NAMES.index(n) for n in ('RShoulder', 'LShoulder')),
    'upper_arm': tuple(NAMES.index(n) for n in ('RArm', 'LArm')),
    'forearm': tuple(NAMES.index(n) for n in ('RArm1', 'LArm1')),
    'wrist_hand': tuple(NAMES.index(n) for n in ('RHand', 'LHand')),
    'finger': tuple(i for i, n in enumerate(NAMES)
                    if n.startswith(('RHand', 'LHand')) and n not in ('RHand', 'LHand')),
}


def rms(value):
    return float(np.sqrt(np.mean(np.square(value), dtype=np.float64)))


def average(values):
    return float(np.mean(values, dtype=np.float64))


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing evidence: {OUT}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Local CUDA is required for bounded candidate audit')
    screen_protocol = json.loads((SCREEN / 'protocol.json').read_text(encoding='utf-8'))
    screen_report = json.loads((SCREEN / 'report.json').read_text(encoding='utf-8'))
    prior = json.loads((BASE / 'generated_history_screen/protocol.json').read_text(encoding='utf-8'))
    source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    candidate_path = SCREEN / 'screen_candidate_weights.pt'
    assert file_hash(source_path) == screen_protocol['checkpoint_sha256']
    assert pilot.code_fingerprint() == screen_protocol['source_code_sha256']
    source = torch.load(source_path, map_location='cpu')
    candidate = torch.load(candidate_path, map_location='cpu')
    assert candidate['status'] == 'SCREEN_CANDIDATE_NOT_PRODUCTION'
    assert candidate['source_checkpoint_sha256'] == screen_protocol['checkpoint_sha256']
    assert candidate['config'] == source['config']
    assert all(torch.equal(weight, source['encoder'][name])
               for name, weight in candidate['encoder'].items()
               if not name.startswith('encoder_ges.'))
    validate_training_logic_checkpoint(candidate['config'])
    opt = SimpleNamespace(**candidate['config'])
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
    cache = ROOT / 'data/BEAT/beat_cache' / pilot.CACHE
    opt.mean_pose_path = str(cache / 'train') + '/'
    opt.train_data_path = str(cache / 'train') + '/'
    opt.val_data_path = str(cache / 'val') + '/'
    opt.new_cache = opt.rebuild_motion_cache = False
    assert (opt.fm_solver, opt.fm_sample_steps, opt.n_poses) == ('rk4', 50, 34)
    assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
            opt.fm_rotation_smoothing_strength) == (0, 0, 0)
    datasets = {split: BeatDataset(opt, split, build_cache=False)
                for split in ('train', 'val')}
    assert (len(datasets['train']), len(datasets['val'])) == (38468, 4609)
    for split in datasets:
        root = Path(getattr(opt, split + '_data_path'))
        assert validate_axis_angle_stats(root) == opt.axis_angle_stats_id
        manifest = json.loads((root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
        assert manifest['cache_id'] == opt.motion_cache_ids[split]
    trained_indices = set(screen_protocol['original_train_indices']) | set(
        screen_protocol['additional_unique_train_indices'])
    assert len(trained_indices) == 512
    train_chains = []
    selected_train = set()
    for start in TRAIN_STARTS:
        for shift in (0, 100, 200, 300, 400):
            chain = choose_chains(datasets['train'], 'train', (start + shift,), 6)[0]
            scored = set(chain['indices'][1:6])
            if scored.isdisjoint(trained_indices | selected_train):
                train_chains.append(chain)
                selected_train.update(scored)
                break
        else:
            raise RuntimeError(f'No held-out continuous train chain near {start}')
    train_indices = [chain['indices'][offset] for chain in train_chains for offset in range(1, 6)]
    assert len(train_indices) == 20 and len(selected_train) == 20
    val_chains = prior['chains']['val']
    assert len(val_chains) == 4 and len(train_chains) == 4
    std = np.maximum(np.load(cache / 'train/axis_angle_std.npy'), .01)
    assert std.shape == (141,)
    physical_std = std.reshape(47, 3)
    batches = {}
    for split, chains in (('train', train_chains), ('val', val_chains)):
        for offset in range(1, 6):
            rows = [datasets[split][chain['indices'][offset]] for chain in chains]
            batches[split, offset] = batch(rows, opt.device)
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.to(opt.device).eval()
    results = []
    hashes = {}
    for label, weights in (('source_e4', source['encoder']),
                           ('pink_candidate', candidate['encoder'])):
        model.load_state_dict(weights, strict=True)
        hashes[label] = state_hash(model)
        if label == 'pink_candidate':
            assert hashes[label] == screen_report['adapted_state_sha256']
        for split in ('train', 'val'):
            for offset in range(1, 6):
                data, cond, _ = batches[split, offset]
                clean = data[1]
                prefix = intervention(clean, clean, 'gt_both')
                kwargs = {'audio_emb': data[0], 'person_id': data[2],
                          'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
                          'add_cond': cond, 'pe_type': opt.PE,
                          'y': normalize_prefix_condition(clean, prefix)}
                for seed in SEEDS:
                    generator = torch.Generator(device=opt.device)
                    generator.manual_seed(seed + offset * 100003)
                    noise = torch.randn(clean.shape, device=opt.device, generator=generator)
                    target = noise - clean
                    for time in TIMES:
                        state = (1 - time) * clean + time * noise
                        with torch.inference_mode():
                            predicted = model(state,
                                timesteps=torch.full((4,), time * 1000, device=opt.device),
                                **kwargs)
                        residual = (predicted[:, 20:30, :141] -
                                    target[:, 20:30, :141]).reshape(4, 10, 47, 3)
                        null_residual = (-state[:, 20:30, :141] -
                                         target[:, 20:30, :141]).reshape(4, 10, 47, 3)
                        expected = target[:, 20:30, :141].reshape(4, 10, 47, 3)
                        for chain in range(4):
                            raw = residual[chain].cpu().numpy()
                            null = null_residual[chain].cpu().numpy()
                            truth = expected[chain].cpu().numpy()
                            scores = {}
                            for group, indices in GROUPS.items():
                                model_rms = rms(raw[:, indices])
                                null_rms = rms(null[:, indices])
                                scores[group] = {
                                    'normalized_rms': model_rms,
                                    'null_minus_xt_normalized_rms': null_rms,
                                    'model_over_null_rms_ratio': model_rms / null_rms,
                                    'axis_angle_rad_rms': rms(
                                        raw[:, indices] * physical_std[list(indices)]),
                                    'target_normalized_rms': rms(truth[:, indices]),
                                }
                            results.append({'model': label, 'split': split, 'offset': offset,
                                'seed': seed, 'chain': chain + 1, 't': time, 'groups': scores})
                print(f'FORWARD_ONLY model={label} split={split} offset={offset}', flush=True)
    assert len(results) == 2 * 2 * 5 * 2 * 4 * 4
    aggregates = []
    for label in ('source_e4', 'pink_candidate'):
        for split in ('train', 'val'):
            for time in TIMES:
                subset = [r for r in results if r['model'] == label and
                          r['split'] == split and r['t'] == time]
                assert len(subset) == 40
                aggregates.append({'model': label, 'split': split, 't': time,
                    'groups': {group: {field: average([
                        r['groups'][group][field] for r in subset])
                        for field in ('normalized_rms', 'null_minus_xt_normalized_rms',
                                      'model_over_null_rms_ratio', 'axis_angle_rad_rms',
                                      'target_normalized_rms')}
                        for group in GROUPS}})
    rise = []
    for label in ('source_e4', 'pink_candidate'):
        for split in ('train', 'val'):
            for group in GROUPS:
                count = 0
                changes = []
                for seed in SEEDS:
                    for offset in range(1, 6):
                        for chain in range(1, 5):
                            def value(time):
                                selected = [r for r in results if r['model'] == label and
                                    r['split'] == split and r['seed'] == seed and
                                    r['offset'] == offset and r['chain'] == chain and r['t'] == time]
                                assert len(selected) == 1
                                return selected[0]['groups'][group]['normalized_rms']
                            first, last = value(.5), value(.02)
                            count += last > first
                            changes.append(100 * (last / first - 1))
                rise.append({'model': label, 'split': split, 'group': group,
                    'rise_count': count, 'case_count': len(changes),
                    'mean_case_rise_pct': average(changes),
                    'median_case_rise_pct': float(np.median(changes))})
    report = {'status': 'READ_ONLY_TRAIN_VAL_GT_BRIDGE_JOINT_FIELD_WITH_NOISE_NULL',
        'source_checkpoint_sha256': screen_protocol['checkpoint_sha256'],
        'candidate_weights_sha256': file_hash(candidate_path),
        'model_state_hashes': hashes,
        'train_chains': [{'start': chain['start'], 'indices': chain['indices']}
                         for chain in train_chains],
        'train_examples_seen_by_candidate_short_screen': 0,
        'val_chains': [{'start': chain['start'], 'indices': chain['indices']}
                       for chain in val_chains],
        'noise_seeds': list(SEEDS), 'times': list(TIMES),
        'scoring': 'Free committed frames [20,30), FM target velocity residual in normalized axis-angle channels and denormalized axis-angle coordinate rad; not SO(3) geodesic error',
        'joint_groups': {name: [NAMES[i] for i in indices] for name, indices in GROUPS.items()},
        'cases': results, 'aggregate': aggregates, 'rises': rise,
        'training_updates': 0, 'default_changed': False,
        'limitations': [
            'GT future and GT prefix are injected; these are teacher-forced field checks, not deployable generated motions.',
            'Candidate 64-step screen did not see selected train rows, but source E4 trained on the train split.',
            'Train and validation chains have different speakers/content; split differences do not isolate generalization causally.',
            'No 0.02 prefix context noise in this deterministic control; it is not an exact train-batch replay.',
            'Field residual is in FM axis-angle coordinates, not SO(3) physical angular velocity or jerk.',
            'The null v=-x_t is an untuned reference, not a proven Bayes-optimal predictor or rigorous noise floor.',
            'As t tends to zero, the per-sample FM target includes Gaussian noise not identifiable from clean x0; residual rise alone is not model degradation.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'train_chains': [r['start'] for r in train_chains],
                      'rise': rise,
                      'by_t': [{k: item[k] for k in ('model', 'split', 't')} |
                               {'forearm': item['groups']['forearm']['normalized_rms'],
                                'forearm_null': item['groups']['forearm']['null_minus_xt_normalized_rms'],
                                'upper_arm': item['groups']['upper_arm']['normalized_rms'],
                                'upper_arm_null': item['groups']['upper_arm']['null_minus_xt_normalized_rms'],
                                'all_47': item['groups']['all_47']['normalized_rms']}
                               for item in aggregates]}, indent=2))


if __name__ == '__main__':
    main()
