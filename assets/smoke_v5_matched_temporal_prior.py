"""One real-batch, zero-update smoke for the isolated E-038 AR(1) source."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import DDPMTrainer_beat, UniDiffuser, file_hash, state_hash
from probe_v5_generated_history import BASE, ROOT, batch, history_condition
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint
from v5_matched_temporal_prior import MatchedTemporalPriorFlowMatching, PRIOR_ID, RHO
from models.flow_matching import FlowMatching


OUT = BASE / 'gesture_only_matched_prior_smoke'


def main():
    if OUT.exists():
        raise FileExistsError(f'Preserve existing smoke evidence: {OUT}')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('Real E-038 smoke requires local CUDA')
    control = json.loads((BASE / 'gesture_only_low_lr_screen/protocol.json').read_text())
    prior = json.loads((BASE / 'generated_history_screen/protocol.json').read_text())
    checkpoint = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
    assert file_hash(checkpoint) == control['checkpoint_sha256']
    assert pilot.code_fingerprint() == control['source_code_sha256']
    source = torch.load(checkpoint, map_location='cpu')
    validate_training_logic_checkpoint(source['config'])
    opt = SimpleNamespace(**source['config'])
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
    opt.mean_pose_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train') + '/'
    opt.train_data_path = opt.mean_pose_path
    opt.val_data_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'val') + '/'
    opt.new_cache = opt.rebuild_motion_cache = False
    opt.gradient_diagnostics_every = 0
    opt.batch_size, opt.grad_accum_steps = 8, 1
    assert (opt.fm_prefix_frames, opt.fm_future_lookahead_frames, opt.n_poses) == (20, 4, 34)
    assert (opt.fm_solver, opt.fm_sample_steps, opt.fm_transition_blend) == ('rk4', 50, 0)
    data = BeatDataset(opt, 'train', build_cache=False)
    assert len(data) == 38468
    root = Path(opt.train_data_path)
    assert validate_axis_angle_stats(root) == opt.axis_angle_stats_id
    manifest = json.loads((root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
    assert manifest['cache_id'] == opt.motion_cache_ids['train']
    indices = [chain['start'] + 1 for chain in prior['chains']['train']]
    rows = [data[index] for index in indices]
    torch.manual_seed(2468)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
                        num_frames=opt.n_poses, num_layers=opt.num_layers,
                        latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                        no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(source['encoder'], strict=True)
    model.to(opt.device)
    initial_hash = state_hash(model)
    stats = {'mean': data.mean_pose_axis_angle, 'std': data.std_pose_axis_angle,
             'face_std': data.std_facial}
    observed = {}
    for name, flow_class in (('iid', FlowMatching), ('matched_ar1', MatchedTemporalPriorFlowMatching)):
        model.load_state_dict(source['encoder'], strict=True)
        model.zero_grad(set_to_none=True)
        model.train()
        trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
        trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 4
        trainer.encoder, trainer.diffusion = model, flow_class(opt)
        trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
        trainer.axis_angle_mean = torch.from_numpy(stats['mean']).float()
        trainer.axis_angle_std = torch.from_numpy(stats['std']).float().clamp_min(.01)
        trainer.face_std = stats['face_std']
        model_data, condition, trainer.in_sem = batch(rows, opt.device)
        torch.manual_seed(100000)
        prefix = history_condition(model_data[1], torch.zeros_like(model_data[1]), False)
        trainer.forward(model_data, add_cond=condition, inpaint_dict=prefix)
        loss = trainer.update(step_optimizer=False)
        gestures = [p.grad for n, p in model.named_parameters()
                    if n.startswith('encoder_ges.') and p.grad is not None]
        if not gestures or not all(torch.isfinite(value).all() for value in gestures):
            raise RuntimeError('Missing or nonfinite gesture gradient in E-038 smoke')
        assert all(np.isfinite(value) for value in loss.values())
        observed[name] = {'losses': loss,
            'flow_time': trainer.fm_training_times.detach().cpu().tolist(),
            'known_mask': prefix['outpainting_mask'].detach().cpu(),
            'expression_condition': prefix['gt'][..., 141:].detach().cpu(),
            'expression_field_target': trainer.real_noise[..., 141:].detach().cpu(),
            'gesture_gradient_l2': float(torch.sqrt(sum(torch.sum(g.detach() ** 2)
                                             for g in gestures)).cpu()),
            'finite_all_parameters': all(torch.isfinite(p).all() for p in model.parameters())}
        print(f'E038_SMOKE {name} loss={loss["final_loss"]:.6f}', flush=True)
    model.load_state_dict(source['encoder'], strict=True)
    assert state_hash(model) == initial_hash
    assert torch.equal(observed['iid']['known_mask'], observed['matched_ar1']['known_mask'])
    assert torch.equal(observed['iid']['expression_condition'], observed['matched_ar1']['expression_condition'])
    assert torch.equal(observed['iid']['expression_field_target'],
                       observed['matched_ar1']['expression_field_target'])
    assert observed['iid']['flow_time'] == observed['matched_ar1']['flow_time']
    assert pilot.code_fingerprint() == control['source_code_sha256']
    assert file_hash(checkpoint) == control['checkpoint_sha256']
    result = {'status': 'REAL_BATCH_ZERO_UPDATE_MATCHED_TEMPORAL_SOURCE_SMOKE',
        'prior_id': PRIOR_ID, 'rho': RHO,
        'source_checkpoint_sha256': control['checkpoint_sha256'],
        'source_code_sha256': control['source_code_sha256'],
        'cache_id': manifest['cache_id'], 'train_indices': indices,
        'training_updates': 0, 'model_state_restored_exactly': True,
        'paired_condition_mask_expression_and_time_equal': True,
        'losses': {name: item['losses'] for name, item in observed.items()},
        'gesture_gradient_l2': {name: item['gesture_gradient_l2']
                                for name, item in observed.items()},
        'finite_all_parameters': {name: item['finite_all_parameters']
                                  for name, item in observed.items()},
        'limitations': [
            'One train batch, no optimizer step, no validation output or proof of improved motion.',
            'The prior is an experimental scoped subclass, not a production sampler or deployable checkpoint config.',
        ]}
    OUT.mkdir()
    (OUT / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({'losses': result['losses'],
                      'gesture_gradient_l2': result['gesture_gradient_l2']}, indent=2))


if __name__ == '__main__':
    main()
