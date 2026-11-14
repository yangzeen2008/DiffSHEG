"""Read-only full-model counterfactual v5 objective probe on bound cached data.

Never constructs an optimizer, resumes training, or writes a checkpoint.
The v4 checkpoint is an evaluation point, not a v5-trained model.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.flow_matching import FlowMatching
from models.transformer import UniDiffuser
from trainers.ddpm_beat_trainer import DDPMTrainer_beat
from utils.gradient_diagnostics import loss_gradient_report
from utils.prefix_conditioning import make_ground_truth_prefix_condition
from utils.temporal_training import validate_auxiliary_options

OUT = ROOT / 'bvh_output/root_motion_validation/local_v5_probe'
CHECKPOINT = ROOT / 'checkpoints/beat/beat_FM_aa_principal_v4_lookahead4_pilot_v1/model/ckpt_e004.tar'
EXPECTED_HASH = '7a3807f2a2c5ecb996507c91a7eeadbaadf581d2c777445e55ecf2345a716363'


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cached_batch(bundle, split, indices, device):
    def stack(field):
        return torch.from_numpy(np.stack([
            bundle[f'{split}__{idx:05d}__{field}'] for idx in indices])).to(device).float()
    motion = torch.cat((stack('pose_axis_angle'), stack('facial')), dim=-1)
    # Match BEATDataset interpolation, including align_corners=True.
    hubert = torch.stack([F.interpolate(torch.from_numpy(
        bundle[f'{split}__{idx:05d}__hubert']).float().T.unsqueeze(0),
        size=motion.shape[1], mode='linear', align_corners=True).squeeze(0).T
        for idx in indices]).to(device)
    ids = F.one_hot(stack('vid').long().reshape(-1), num_classes=30).float()
    assert motion.shape == (len(indices), 34, 192)
    assert hubert.shape == (len(indices), 34, 1024)
    return [stack('mel'), motion, ids], {'pretrain_aud_feat': hubert}, stack('sem')


def main():
    destination = OUT / 'gradient_report.json'
    rows_path = OUT / 'gradient_cases.jsonl'
    if destination.exists() or rows_path.exists():
        raise FileExistsError('Existing diagnostic evidence will not be overwritten')
    assert torch.cuda.is_available(), 'This bounded full-model probe requires local CUDA'
    torch.set_num_threads(4)
    torch.manual_seed(1234)
    device = torch.device('cuda:0')
    assert file_hash(CHECKPOINT) == EXPECTED_HASH
    download = json.loads((OUT / 'download.json').read_text())
    assert file_hash(OUT / 'samples.npz') == download['bundle_sha256']
    bundle = np.load(OUT / 'samples.npz', allow_pickle=False)
    manifest = json.loads(bundle['manifest'].tobytes())
    checkpoint = torch.load(CHECKPOINT, map_location='cpu')
    opt = SimpleNamespace(**checkpoint['config'])
    source_version = opt.training_logic_version
    assert source_version == 4 and opt.beat_cache_name == manifest['cache']
    for split in ('train', 'val'):
        motion = manifest['splits'][split]['motion']
        assert motion['cache_version'] == 4
        assert motion['axis_angle_stats_id'] == opt.axis_angle_stats_id
        assert motion['cache_id'] == manifest['splits'][split]['hubert']['source_motion_cache_id']
    opt.device, opt.mode, opt.is_train = device, 'test', False
    opt.fm_joint_expression_temporal = True
    opt.expression_vel_loss_weight = 100.
    opt.expression_acc_loss_weight = 50.
    opt.expression_jerk_loss_weight = 10.
    opt.gradient_diagnostics_every = 0
    opt.mean_pose_path = str(ROOT / 'bvh_output/root_motion_validation/principal_v4/metadata/train')
    validate_auxiliary_options(opt)
    model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
        num_frames=opt.n_poses, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
        no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    model.load_state_dict(checkpoint['encoder'], strict=True)
    del checkpoint
    model.to(device).eval()
    before = state_hash(model)
    trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
    trainer.opt, trainer.device, trainer.epoch = opt, device, 4
    trainer.encoder, trainer.diffusion = model, FlowMatching(opt)
    trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
    trainer.axis_angle_mean = torch.from_numpy(bundle['stats__axis_angle_mean.npy']).float()
    trainer.axis_angle_std = torch.from_numpy(bundle['stats__axis_angle_std.npy']).float().clamp_min(.01)
    trainer.face_std = bundle['stats__facial52__json_std.npy']
    report = {'scope': 'Counterfactual v5 loss gradients at fixed v4 weights; eval mode, FP32; no optimizer or sampling-quality claim',
        'checkpoint_sha256': EXPECTED_HASH, 'source_training_logic': source_version,
        'bundle_sha256': download['bundle_sha256'], 'cache': manifest['cache'],
        'device': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'expression_weights': [100, 50, 10], 'seed': 1234,
        'cases': []}
    batches = [('train', [0, 1000], 'noisy_gt'),
               ('train', [10000, 30000], 'no_prefix'),
               ('val', [0, 2000], 'noisy_gt')]
    for split, indices, context in batches:
        data, cond, trainer.in_sem = cached_batch(bundle, split, indices, device)
        torch.manual_seed(1234)
        prefix = make_ground_truth_prefix_condition(data[1], 20 if context == 'noisy_gt' else 0)
        if context == 'noisy_gt':
            prefix['gt'] = torch.where(prefix['outpainting_mask'],
                data[1] + .02 * torch.randn_like(data[1]), data[1])
        for fixed_t in (.1, .5, .9):
            torch.manual_seed(5678)  # Same endpoint noise at each controlled t.
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            original_rand = torch.rand
            calls = []
            def fixed_rand(*args, **kwargs):
                # Prefix is explicit; intercept only FlowMatching's time draw.
                if args == (len(indices),) and kwargs == {'device': device}:
                    calls.append(True)
                    return torch.full((len(indices),), fixed_t, device=device)
                return original_rand(*args, **kwargs)
            with patch('models.flow_matching.torch.rand', side_effect=fixed_rand):
                trainer.forward(data, add_cond=cond, inpaint_dict=prefix)
            assert len(calls) == 1
            torch.testing.assert_close(trainer.fm_training_times,
                torch.full((len(indices),), fixed_t, device=device))
            logs = trainer.backward_G()
            gradients = loss_gradient_report(trainer.loss_terms, model.named_parameters())
            torch.cuda.synchronize()
            row = {'split': split, 'indices': indices, 'context': context, 'time': fixed_t,
                'losses': gradients, 'final_loss': logs['final_loss'],
                'seconds': time.perf_counter() - started,
                'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20,
                'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20}
            assert all(p.grad is None for p in model.parameters())
            report['cases'].append(row)
            with rows_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row) + '\n')
            print(json.dumps({k: row[k] for k in ('split', 'indices', 'context', 'time',
                'seconds', 'peak_allocated_mib', 'final_loss')}), flush=True)
    report['state_sha256_before'] = before
    report['state_sha256_after'] = state_hash(model)
    assert report['state_sha256_after'] == before
    assert file_hash(CHECKPOINT) == EXPECTED_HASH
    report['no_model_or_checkpoint_update'] = True
    destination.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(str(destination), flush=True)


if __name__ == '__main__':
    main()
