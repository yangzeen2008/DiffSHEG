"""Pre-registered E-038 64-update matched-prior screen; never a production run."""
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import local_v5_pilot as pilot
from analyze_full_validation_transitions import ARM_JOINTS, CANONICAL_SPINE_NECK_141_JOINTS
from datasets.beat import BeatDataset
from diagnose_local_v5_prefix import grouped_metrics
from probe_local_prefix_modalities import intervention
from probe_local_v5_gradients import DDPMTrainer_beat, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch, history_condition
from trace_v5_gesture_only_ode import rotations, score
from train_local_v5_paired_short import extra_metrics, tensor_hash
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint
from v5_matched_temporal_prior import MatchedTemporalPriorFlowMatching, PRIOR_ID, RHO


OUT = BASE / 'gesture_only_matched_prior_screen'
CONTROL = BASE / 'gesture_only_low_lr_screen'
SEEDS = (1234, 5678)
ARM_INDICES = [CANONICAL_SPINE_NECK_141_JOINTS.index(name) for name in ARM_JOINTS]


def spread(outputs, mean, std):
    first = outputs[SEEDS[0]][1:, :, 20:30].reshape(-1, 10, 192)
    second = outputs[SEEDS[1]][1:, :, 20:30].reshape(-1, 10, 192)
    a = rotations(first, mean, std)
    b = rotations(second, mean, std)
    delta = np.swapaxes(a, -1, -2) @ b
    degrees = np.rad2deg(Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude())
    return float(np.mean(degrees.reshape(-1, 10, 47)[:, :, ARM_INDICES]))


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing E-038 screen: {OUT}')
    started = time.perf_counter()
    OUT.mkdir()
    def save(name, value):
        with (OUT / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2)
    def status(stage, **extra):
        value = {'stage': stage, 'seconds': time.perf_counter() - started, **extra}
        (OUT / 'status.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    try:
        status('PREFLIGHT')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available():
            raise RuntimeError('E-038 real short screen requires local CUDA')
        smoke = json.loads((BASE / 'gesture_only_matched_prior_smoke/report.json').read_text())
        assert smoke['status'] == 'REAL_BATCH_ZERO_UPDATE_MATCHED_TEMPORAL_SOURCE_SMOKE'
        assert smoke['prior_id'] == PRIOR_ID and smoke['rho'] == RHO
        control_protocol = json.loads((CONTROL / 'protocol.json').read_text())
        control_report = json.loads((CONTROL / 'report.json').read_text())
        original = json.loads((BASE / 'generated_history_screen/protocol.json').read_text())
        control_logs = [json.loads(line) for line in (CONTROL / 'training.jsonl').read_text().splitlines()]
        assert len(control_logs) == len(original['schedule']) == 64
        assert control_report['status'] == 'BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL'
        assert control_report['screen_candidate_weights_saved']
        source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
        assert file_hash(source_path) == control_protocol['checkpoint_sha256']
        assert pilot.code_fingerprint() == control_protocol['source_code_sha256']
        source = torch.load(source_path, map_location='cpu')
        validate_training_logic_checkpoint(source['config'])
        source_config = dict(source['config'])
        opt = SimpleNamespace(**source['config'])
        opt.lr = .00002
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
        opt.mean_pose_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train') + '/'
        opt.train_data_path = opt.mean_pose_path
        opt.val_data_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'val') + '/'
        opt.new_cache = opt.rebuild_motion_cache = False
        opt.gradient_diagnostics_every = 0
        opt.batch_size, opt.grad_accum_steps = 8, 1
        assert (opt.fm_prefix_frames, opt.fm_future_lookahead_frames, opt.n_poses) == (20, 4, 34)
        assert (opt.fm_solver, opt.fm_sample_steps) == ('rk4', 50)
        assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
                opt.fm_rotation_smoothing_strength) == (0, 0, 0)
        datasets = {split: BeatDataset(opt, split, build_cache=False) for split in ('train', 'val')}
        for split, dataset in datasets.items():
            root = Path(getattr(opt, split + '_data_path'))
            manifest = json.loads((root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
            assert validate_axis_angle_stats(root) == opt.axis_angle_stats_id
            assert manifest['cache_id'] == opt.motion_cache_ids[split]
        assert (len(datasets['train']), len(datasets['val'])) == (38468, 4609)
        train_indices = control_protocol['original_train_indices'] + control_protocol['additional_unique_train_indices']
        assert len(train_indices) == len(set(train_indices)) == 512
        train_rows = [datasets['train'][i] for i in train_indices]
        row_banks = [train_rows[epoch * 64:(epoch + 1) * 64] for epoch in range(8)]
        val_rows = [[datasets['val'][chain['indices'][offset]] for chain in original['chains']['val']]
                    for offset in range(6)]
        assert all(len(rows) == 4 for rows in val_rows)
        save('protocol.json', {
            'status': 'PRE_REGISTERED_EXPERIMENTAL_64_UPDATE_SCREEN',
            'prior_id': PRIOR_ID, 'rho': RHO,
            'only_changed_factor': 'Joint gesture source prior: iid Gaussian -> stationary AR(1), matched between train and sampling, shared known/free field',
            'checkpoint_sha256': control_protocol['checkpoint_sha256'],
            'source_code_sha256': control_protocol['source_code_sha256'],
            'control_protocol': str(CONTROL / 'protocol.json'),
            'pre_registered_record': 'paper-workbench/records/2026-09-25-v5-matched-temporal-prior-screen.md',
            'training_steps': 64, 'effective_batch': 8, 'learning_rate': opt.lr,
            'source_optimizer_step': 755, 'same_512_train_indices': True,
            'same_training_schedule': True, 'same_two_seeds': SEEDS,
            'postprocessing': False, 'production_code_modified': False,
            'five_epoch_or_long_training': False})
        torch.manual_seed(2468)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                            num_frames=opt.n_poses, num_layers=opt.num_layers,
                            latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                            no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(source['encoder'], strict=True)
        model.to(opt.device)
        initial_hash = state_hash(model)
        assert initial_hash == control_report['initial_state_sha256']
        non_gesture = {name: value.detach().cpu().clone()
                       for name, value in model.state_dict().items()
                       if not name.startswith('encoder_ges.')}
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
        optimizer.load_state_dict(source['opt_encoder'])
        optimizer.param_groups[0]['lr'] = opt.lr
        assert {int(state['step']) for state in optimizer.state.values()} == {755}
        assert optimizer.param_groups[0]['lr'] == opt.lr
        del source
        gc.collect()
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 4
        trainer.encoder, trainer.diffusion = model, MatchedTemporalPriorFlowMatching(opt)
        trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
        mean = datasets['train'].mean_pose_axis_angle
        std = np.maximum(datasets['train'].std_pose_axis_angle, .01)
        trainer.axis_angle_mean = torch.from_numpy(mean).float()
        trainer.axis_angle_std = torch.from_numpy(std).float()
        trainer.face_std = datasets['train'].std_facial
        trainer.opt_encoder = optimizer
        status('TRAINING', total_steps=64)
        for step, ids in enumerate(original['schedule']):
            model.train()
            data, cond, trainer.in_sem = batch([row_banks[step // 8][i] for i in ids], opt.device)
            torch.manual_seed(100000 + step)
            prefix = history_condition(data[1], torch.zeros_like(data[1]), False)
            paired = tensor_hash(prefix['outpainting_mask'], prefix['gt'][..., 141:],
                                 torch.cuda.get_rng_state())
            trainer.forward(data, add_cond=cond, inpaint_dict=prefix)
            paired += tensor_hash(trainer.fm_training_times, torch.cuda.get_rng_state())
            assert paired == control_logs[step]['paired_rng_mask_face_sha256'], step
            losses = trainer.update(step_optimizer=False)
            if not all(np.isfinite(value) for value in losses.values()):
                raise RuntimeError(f'Nonfinite E-038 training loss at step {step + 1}')
            trainer.clip_norm([model])
            for name, param in model.named_parameters():
                if not name.startswith('encoder_ges.'):
                    param.grad = None
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                for name, buffer in model.named_buffers():
                    if name in non_gesture:
                        buffer.copy_(non_gesture[name].to(buffer.device))
            if step == 0:
                reference = control_logs[0]['losses']
                for key in ('loss_expression_vel', 'loss_expression_acc', 'loss_expression_jerk'):
                    assert abs(losses[key] - reference[key]) < 1e-5, (key, losses[key], reference[key])
            with (OUT / 'training.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'step': step + 1,
                    'paired_rng_mask_face_sha256': paired, 'losses': losses}) + '\n')
            if step == 0 or (step + 1) % 16 == 0:
                status('TRAINING', step=step + 1, loss=losses['final_loss'])
        for name, param in model.named_parameters():
            expected = 819 if name.startswith('encoder_ges.') else 755
            assert int(optimizer.state[param]['step']) == expected
        for name, value in model.state_dict().items():
            if name in non_gesture:
                assert torch.equal(value.cpu(), non_gesture[name]), name
        model.zero_grad(set_to_none=True)
        model.eval()
        adapted_hash = state_hash(model)
        sampler = MatchedTemporalPriorFlowMatching(opt)
        stats = {'stats__axis_angle_mean.npy': mean,
                 'stats__axis_angle_std.npy': datasets['train'].std_pose_axis_angle,
                 'stats__facial52__json_std.npy': datasets['train'].std_facial}
        outputs = {}
        rows = []
        for seed in SEEDS:
            previous = None
            predictions, targets = [], []
            for offset, selected in enumerate(val_rows):
                data, cond, _ = batch(selected, opt.device)
                prefix = intervention(data[1], previous, 'rolling')
                torch.manual_seed(seed + offset * 100003)
                kwargs = {'audio_emb': data[0], 'person_id': data[2],
                          'length': torch.full((4,), 34, device=opt.device, dtype=torch.long),
                          'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
                with torch.inference_mode():
                    prediction = sampler.sample_with_inpaint(
                        model, data[1].shape, kwargs, prefix,
                        progress=False, device=opt.device)
                assert torch.isfinite(prediction).all()
                known = prefix['outpainting_mask']
                torch.testing.assert_close(prediction[known], prefix['gt'][known], atol=0, rtol=0)
                previous = prediction
                predictions.append(prediction.cpu().numpy().copy())
                targets.append(data[1].cpu().numpy().copy())
                status('EVALUATING', seed=seed, windows_per_chain=offset + 1)
            outputs[seed] = np.stack(predictions)
            target = np.stack(targets)
            for chain, selected in enumerate(original['chains']['val']):
                pred = outputs[seed][1:, chain]
                truth = target[1:, chain]
                metrics = extra_metrics(pred, truth, stats)
                metrics.update(grouped_metrics(pred, truth, stats))
                rows.append({'seed': seed, 'chain_start': selected['start'], 'metrics': metrics})
        assert state_hash(model) == adapted_hash
        with np.load(CONTROL / 'outputs.npz', allow_pickle=False) as archived:
            np.testing.assert_array_equal(target, archived['target'])
            reference_outputs = {seed: archived[f'gesture_only_low_lr__{seed}'].copy()
                                 for seed in SEEDS}
        expression_equal = all(np.array_equal(outputs[seed][..., 141:],
                                              reference_outputs[seed][..., 141:])
                               for seed in SEEDS)
        def total_metrics(values):
            pred = np.concatenate([values[seed][1:].reshape(-1, 34, 192) for seed in SEEDS])
            truth = np.concatenate([target[1:].reshape(-1, 34, 192)] * len(SEEDS))
            result = extra_metrics(pred, truth, stats)
            result.update(grouped_metrics(pred, truth, stats))
            return result
        aggregate = total_metrics(outputs)
        control_aggregate = total_metrics(reference_outputs)
        for key in control_report['aggregate']:
            assert abs(control_aggregate[key] - control_report['aggregate'][key]) < 1e-5, key
        paired_jerk_improved = sum(
            row['metrics']['arm_interior_jerk_rms_deg_per_frame3'] <
            next(ref for ref in control_report['rows'] if ref['seed'] == row['seed']
                 and ref['chain_start'] == row['chain_start'])['metrics']['arm_interior_jerk_rms_deg_per_frame3']
            for row in rows)
        def arm_speed(values):
            pred, truth = [], []
            for seed in SEEDS:
                for offset in range(1, 6):
                    for chain in range(4):
                        value = score(values[seed][offset, chain], target[offset, chain],
                                      mean, std, ARM_INDICES)
                        gt = score(target[offset, chain], target[offset, chain],
                                   mean, std, ARM_INDICES)
                        pred.append(value['arm_speed_rms_deg_per_frame'])
                        truth.append(gt['arm_speed_rms_deg_per_frame'])
            return float(np.mean(pred)), float(np.mean(truth))
        speed, gt_speed = arm_speed(outputs)
        baseline_speed, same_gt_speed = arm_speed(reference_outputs)
        assert abs(gt_speed - same_gt_speed) < 1e-12
        diversity = spread(outputs, mean, std)
        baseline_diversity = spread(reference_outputs, mean, std)
        speed_ratio, baseline_ratio = speed / gt_speed, baseline_speed / gt_speed
        gate = {
            'arm_jerk_mean_at_most_90pct_pink':
                aggregate['arm_interior_jerk_rms_deg_per_frame3'] <=
                .9 * control_aggregate['arm_interior_jerk_rms_deg_per_frame3'],
            'arm_jerk_improved_at_least_6_of_8': paired_jerk_improved >= 6,
            'rotation_mse_at_most_102pct_pink':
                aggregate['rotation_geodesic_mse_rad2'] <=
                1.02 * control_aggregate['rotation_geodesic_mse_rad2'],
            'arm_speed_deviation_from_gt_not_worse':
                abs(speed_ratio - 1) <= abs(baseline_ratio - 1),
            'arm_speed_at_least_95pct_pink': speed >= .95 * baseline_speed,
            'full_gesture_speed_to_gt_between_0p9_and_1p2':
                .9 <= aggregate['gesture_speed_ratio_to_gt'] <= 1.2,
            'two_seed_arm_spread_at_least_95pct_pink': diversity >= .95 * baseline_diversity,
            'expression_bitwise_equal_to_pink': expression_equal,
        }
        passed = all(gate.values())
        saved_candidate = False
        if passed:
            torch.save({'encoder': {name: value.detach().cpu().clone()
                                    for name, value in model.state_dict().items()},
                        'source_config': source_config,
                        'requires_sampler_class': 'MatchedTemporalPriorFlowMatching',
                        'prior_id': PRIOR_ID,
                        'status': 'EXPERIMENTAL_SCREEN_CANDIDATE_NOT_PRODUCTION'},
                       OUT / 'DO_NOT_USE_WITH_WHITE_PRIOR.pt')
            saved_candidate = True
        np.savez_compressed(OUT / 'outputs.npz',
                            **{f'matched_ar1__{seed}': outputs[seed] for seed in SEEDS},
                            target=target)
        save('report.json', {
            'status': 'BOUNDED_MATCHED_PRIOR_SCREEN_COMPLETE_NOT_PILOT_APPROVAL',
            'prior_id': PRIOR_ID, 'rho': RHO,
            'training_updates': 64, 'optimizer_steps_gesture': [755, 819],
            'source_checkpoint_sha256': control_protocol['checkpoint_sha256'],
            'source_code_sha256': control_protocol['source_code_sha256'],
            'initial_state_sha256': initial_hash, 'adapted_state_sha256': adapted_hash,
            'non_gesture_state_unchanged': True,
            'paired_train_rng_condition_and_flow_time': True,
            'model_default_modified': False, 'postprocessing': False,
            'candidate': aggregate, 'pink_control': control_aggregate,
            'cases': rows, 'paired_arm_jerk_improved_count': paired_jerk_improved,
            'arm_speed_deg_per_frame': {'candidate': speed, 'pink': baseline_speed,
                                        'gt': gt_speed},
            'arm_speed_ratio_to_gt': {'candidate': speed_ratio, 'pink': baseline_ratio},
            'two_seed_arm_spread_deg': {'candidate': diversity,
                                       'pink': baseline_diversity},
            'expression_bitwise_equal_to_pink': expression_equal,
            'gate': gate, 'gate_passed': passed,
            'weights_saved_only_if_passed': saved_candidate,
            'source_unchanged': file_hash(source_path) == control_protocol['checkpoint_sha256']
                and pilot.code_fingerprint() == control_protocol['source_code_sha256'],
            'seconds': time.perf_counter() - started,
            'limitations': [
                'One pretrained initialization and only 64 gesture-only updates on 512 known train targets.',
                'Four previously checked validation chains and two seeds; no independent holdout or 100-window confirmation.',
                'Any saved experimental weights require the matched prior and may not be loaded by ordinary white-prior production inference.',
                'Gate failure prohibits parameter tuning on these same eight cases or longer training.',
            ]})
        status('COMPLETE', gate=gate, gate_passed=passed,
               arm_jerk=aggregate['arm_interior_jerk_rms_deg_per_frame3'],
               rotation_mse=aggregate['rotation_geodesic_mse_rad2'])
    except Exception as error:
        status('FAILED', error=repr(error))
        raise


if __name__ == '__main__':
    main()
