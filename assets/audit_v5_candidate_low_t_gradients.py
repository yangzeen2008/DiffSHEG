"""Read-only low-t gesture-branch gradient audit of the saved pink candidate.

No optimizer is constructed. The same train batch, prefix, endpoint noise and
dropout RNG are used at each forced FM time; BN buffers are restored afterwards.
"""
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import DDPMTrainer_beat, FlowMatching, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch, history_condition
from utils.gradient_diagnostics import loss_gradient_report
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


OUT = BASE / 'gesture_only_low_t_gradient_audit'
SCREEN = BASE / 'gesture_only_low_lr_screen'
TIMES = (.02, .1, .22, .5)


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing audit: {OUT}')
    start = time.perf_counter()
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Candidate train-mode gradient audit requires CUDA')
    protocol = json.loads((SCREEN / 'protocol.json').read_text(encoding='utf-8'))
    report = json.loads((SCREEN / 'report.json').read_text(encoding='utf-8'))
    parent = json.loads((BASE / 'generated_history_screen/protocol.json').read_text(encoding='utf-8'))
    source_path = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    candidate_path = SCREEN / 'screen_candidate_weights.pt'
    candidate_hash = file_hash(candidate_path)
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
    opt.train_data_path = opt.mean_pose_path
    opt.new_cache = opt.rebuild_motion_cache = False
    opt.gradient_diagnostics_every = 0
    opt.batch_size, opt.grad_accum_steps = 8, 1
    train = BeatDataset(opt, 'train', build_cache=False)
    assert validate_axis_angle_stats(opt.train_data_path) == opt.axis_angle_stats_id
    assert len(train) == 38468
    indices = [parent['chains']['train'][i % 8]['start'] + 1 + i // 8
               for i in parent['schedule'][0]]
    data, cond, sem = batch([train[index] for index in indices], opt.device)
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(candidate['encoder'], strict=True)
    model.to(opt.device).train()
    initial_hash = state_hash(model)
    assert initial_hash == report['adapted_state_sha256']
    del source
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 4
    trainer.encoder, trainer.diffusion = model, FlowMatching(opt)
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean = torch.from_numpy(train.mean_pose_axis_angle).float()
    trainer.axis_angle_std = torch.from_numpy(train.std_pose_axis_angle).float().clamp_min(.01)
    trainer.face_std, trainer.in_sem = train.std_facial, sem
    torch.manual_seed(100000)
    prefix = history_condition(data[1], torch.zeros_like(data[1]), False)
    original_rand = torch.rand
    rows = []
    parameters = [(name, value) for name, value in model.named_parameters()
                  if name.startswith('encoder_ges.')]
    assert parameters and all(value.requires_grad for _, value in parameters)
    for fixed_time in TIMES:
        torch.manual_seed(100000)
        draws = []
        def fixed_rand(*args, **kwargs):
            if args == (len(indices),) and kwargs == {'device': opt.device}:
                draws.append(True)
                return torch.full((len(indices),), fixed_time, device=opt.device)
            return original_rand(*args, **kwargs)
        with patch('models.flow_matching.torch.rand', side_effect=fixed_rand):
            trainer.forward(data, add_cond=cond, inpaint_dict=prefix)
        assert len(draws) == 1
        torch.testing.assert_close(trainer.fm_training_times,
            torch.full((len(indices),), fixed_time, device=opt.device))
        losses = trainer.backward_G()
        terms = trainer.loss_terms
        gesture = sum(terms[name] for name in
                      ('loss_vel_rec', 'loss_temporal_tail', 'loss_acc_rec', 'loss_jerk_rec'))
        selected = {'loss_model_pred': terms['loss_model_pred'],
                    'gesture_temporal_group': gesture,
                    'gesture_jerk': terms['loss_jerk_rec'],
                    'gesture_tail': terms['loss_temporal_tail'],
                    'loss_x0_rec': terms['loss_x0_rec']}
        gradients = loss_gradient_report(selected, parameters)
        main_norm = gradients['loss_model_pred']['gradient_l2']
        for value in gradients.values():
            value['gradient_l2_ratio_to_main'] = value['gradient_l2'] / main_norm
        assert all(param.grad is None for _, param in parameters)
        with torch.no_grad():
            for name, buffer in model.named_buffers():
                buffer.copy_(candidate['encoder'][name].to(buffer.device))
        assert state_hash(model) == initial_hash
        rows.append({'t': fixed_time, 'losses': losses,
                     'gesture_branch_gradients': gradients})
        print(json.dumps({'t': fixed_time,
            'gesture_temporal_to_main': gradients['gesture_temporal_group']['gradient_l2_ratio_to_main'],
            'jerk_to_main': gradients['gesture_jerk']['gradient_l2_ratio_to_main']}), flush=True)
    assert file_hash(source_path) == protocol['checkpoint_sha256']
    assert file_hash(candidate_path) == candidate_hash
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps({
        'status': 'READ_ONLY_NO_OPTIMIZER_STEP',
        'scope': 'Saved pink candidate, one bound TRAIN batch, same prefix/noise/dropout, forced FM time',
        'times': TIMES, 'train_indices': indices,
        'source_checkpoint_sha256': protocol['checkpoint_sha256'],
        'candidate_weights_sha256': candidate_hash,
        'initial_model_state_sha256': initial_hash, 'final_model_state_sha256': state_hash(model),
        'optimizer_constructed': False, 'optimizer_step_called': False,
        'seconds': time.perf_counter() - start,
        'rows': rows,
        'limitations': ['One train batch; gradient ratios do not establish causal source of rollout jitter.',
                        'GT-prefix training bridge differs from free ODE states and generated histories.',
                        'No model update or closed-loop quality measurement.']
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
