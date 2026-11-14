"""Exactly three fresh, full-size local Adam updates; not a pilot/quality run."""
import json
import time
from types import SimpleNamespace

import numpy as np
import torch

from probe_local_v5_gradients import (OUT, CHECKPOINT, EXPECTED_HASH, ROOT,
    file_hash, state_hash, cached_batch, FlowMatching, UniDiffuser, DDPMTrainer_beat)
from utils.cache_versions import TRAINING_LOGIC_VERSION
from utils.temporal_training import validate_auxiliary_options


def main():
    target = OUT / 'fresh_smoke_3steps.json'
    if target.exists():
        raise FileExistsError(target)
    assert torch.cuda.is_available()
    assert file_hash(CHECKPOINT) == EXPECTED_HASH
    assert json.loads((OUT / 'gradient_report.json').read_text())['no_model_or_checkpoint_update']
    checkpoint = torch.load(CHECKPOINT, map_location='cpu')
    # Architecture/config reference only. Never load v4 weights or optimizer.
    opt = SimpleNamespace(**checkpoint['config'])
    del checkpoint
    download = json.loads((OUT / 'download.json').read_text())
    assert file_hash(OUT / 'samples.npz') == download['bundle_sha256']
    bundle = np.load(OUT / 'samples.npz', allow_pickle=False)
    manifest = json.loads(bundle['manifest'].tobytes())
    assert opt.beat_cache_name == manifest['cache']
    assert opt.axis_angle_stats_id == manifest['splits']['train']['motion']['axis_angle_stats_id']
    opt.name = 'local_v5_fresh_smoke_3steps'
    opt.training_logic_version = TRAINING_LOGIC_VERSION
    opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'train', True, False
    opt.batch_size, opt.workers, opt.persistent_workers = 8, 0, False
    opt.fm_joint_expression_temporal = True
    opt.expression_vel_loss_weight = 100.
    opt.expression_acc_loss_weight = 50.
    opt.expression_jerk_loss_weight = 10.
    opt.gradient_diagnostics_every = 0
    opt.mean_pose_path = str(ROOT / 'bvh_output/root_motion_validation/principal_v4/metadata/train')
    validate_auxiliary_options(opt)
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
        num_frames=opt.n_poses, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
        no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE).to(opt.device)
    before = state_hash(model)
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 0
    trainer.encoder, trainer.diffusion = model, FlowMatching(opt)
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean = torch.from_numpy(bundle['stats__axis_angle_mean.npy']).float()
    trainer.axis_angle_std = torch.from_numpy(bundle['stats__axis_angle_std.npy']).float().clamp_min(.01)
    trainer.face_std = bundle['stats__facial52__json_std.npy']
    trainer.opt_encoder = torch.optim.Adam(model.parameters(), lr=opt.lr)
    report = {'scope': 'Fresh full architecture, real cached data, three optimizer updates only; no checkpoint/FGD/quality claim',
        'initialization': 'random seed 1234; v4 config only, no weight/optimizer restore',
        'training_logic_version': TRAINING_LOGIC_VERSION,
        'bundle_sha256': download['bundle_sha256'], 'reference_checkpoint_sha256': EXPECTED_HASH,
        'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'precision': 'FP32', 'batch_size': 8, 'lr': opt.lr,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'config': {k: v if isinstance(v, (str, int, float, bool, list, dict, type(None))) else str(v)
                   for k, v in vars(opt).items()}, 'steps': []}
    for step in range(3):
        indices = [start + offset for start in (0, 1000, 10000, 30000)
                   for offset in ((0, 1) if step % 2 == 0 else (2, 3))]
        data, cond, trainer.in_sem = cached_batch(bundle, 'train', indices, opt.device)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        trainer.forward(data, add_cond=cond, inpaint_dict={})
        logs = trainer.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert all(np.isfinite(value) for value in logs.values())
        assert logs['loss_expression_jerk'] > 0
        row = {'step': step + 1, 'indices': indices, 'losses': logs,
            'time_samples': trainer.fm_training_times.tolist(),
            'conditional_rows': int(trainer.fm_prefix_condition['outpainting_mask'].any(dim=-1).any(dim=-1).sum()),
            'seconds': elapsed, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
            'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
            'finite_parameters': True}
        report['steps'].append(row)
        print(json.dumps(row), flush=True)
    # Holdout finite-loss check only; not a generated-motion validation score.
    model.eval()
    torch.manual_seed(8888)
    data, cond, trainer.in_sem = cached_batch(bundle, 'val', manifest['indices']['val'], opt.device)
    with torch.no_grad():
        trainer.forward(data, add_cond=cond, inpaint_dict={})
        report['holdout_denoising_loss_only'] = trainer.backward_G()
    assert all(np.isfinite(v) for v in report['holdout_denoising_loss_only'].values())
    report['state_sha256_before'], report['state_sha256_after'] = before, state_hash(model)
    assert report['state_sha256_after'] != before
    assert file_hash(CHECKPOINT) == EXPECTED_HASH
    report['completed_optimizer_steps'] = 3
    report['checkpoint_written'] = False
    target.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(str(target), flush=True)


if __name__ == '__main__':
    main()
