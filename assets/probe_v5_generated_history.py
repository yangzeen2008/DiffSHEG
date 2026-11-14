"""64-update paired history-source screen. Frozen v5 teacher, train-only histories.

Not a resume, full-data pilot, or online scheduled sampling. No checkpoint writes.
Only known gesture history changes; optimizer initialization and all RNG are paired.
"""
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data._utils.collate import default_collate

import local_v5_pilot as pilot
from datasets.beat import BeatDataset
from probe_local_v5_gradients import UniDiffuser, FlowMatching, DDPMTrainer_beat, state_hash, file_hash
from probe_local_prefix_modalities import intervention
from train_local_v5_paired_short import extra_metrics, tensor_hash
from diagnose_local_v5_prefix import grouped_metrics
from utils.prefix_conditioning import make_training_prefix_condition
from utils.window_stitching import audio_windows_are_consecutive
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint

ROOT = pilot.ROOT
BASE = ROOT / 'bvh_output/root_motion_validation/principal_v5_temporalA'
OUT = BASE / 'generated_history_screen'
TRAIN_STARTS = (0, 1000, 5000, 10000, 15000, 20000, 25000, 30000)
VAL_STARTS = (500, 1500, 2500, 3500)
STEPS, BATCH = 64, 8
SEEDS = (1234, 5678)


def history_condition(target, previous, use_generated):
    """Identical mask/noise draws; change only known gesture base, detach teacher."""
    if target.shape != previous.shape or target.shape[1:] != (34, 192):
        raise ValueError('Expected matched [B,34,192] tensors')
    prefix = make_training_prefix_condition(target, prefix_frames=20,
        unconditional_probability=.2, context_noise_std=.02)
    if use_generated:
        mask = prefix['outpainting_mask'][:, :20, :141]
        noise = prefix['gt'][:, :20, :141] - target[:, :20, :141]
        replacement = previous.detach()[:, 10:30, :141] + noise
        prefix['gt'] = prefix['gt'].clone()
        prefix['gt'][:, :20, :141] = torch.where(mask, replacement, prefix['gt'][:, :20, :141])
    prefix['gt'] = torch.where(prefix['outpainting_mask'], prefix['gt'], torch.zeros_like(target))
    return prefix


def choose_chains(dataset, split, starts, count):
    if split not in ('train', 'val') or dataset.loader_type != split:
        raise ValueError('Split mismatch; never source training history from validation')
    selected = []
    for base in starts:
        for start in range(base, base + 51):
            rows = [dataset[i] for i in range(start, start + count)]
            valid = all(torch.equal(a['id'], b['id']) and
                torch.allclose(a['pose_axis_angle'][10:], b['pose_axis_angle'][:24], atol=1e-5, rtol=0) and
                torch.allclose(a['facial'][10:], b['facial'][:24], atol=1e-5, rtol=0) and
                audio_windows_are_consecutive(a['audio'], b['audio'], pose_stride=10, pose_fps=15, audio_fps=16000)
                for a, b in zip(rows, rows[1:]))
            if valid:
                selected.append({'start': start, 'indices': list(range(start, start + count)), 'rows': rows})
                break
        else:
            raise RuntimeError(f'No contiguous {split} chain near {base}; do not invent continuity')
    return selected


def train_history_rows(chains, split):
    if split != 'train':
        raise ValueError('Only training chains can construct training examples')
    return [chain['rows'][offset] for offset in range(1, 9) for chain in chains]


def batch(rows, device):
    d = default_collate(rows)
    target = torch.cat((d['pose_axis_angle'], d['facial']), dim=-1).to(device)
    data = [d['aud_feat'].to(device), target,
            F.one_hot(d['id'].long().reshape(-1), num_classes=30).float().to(device)]
    return data, {'pretrain_aud_feat': d['pretrain_aud_feat'].to(device)}, d['sem'].to(device)


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    def save(name, value):
        with (OUT / name).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2)
    def status(stage, **extra):
        value = {'stage': stage, 'seconds': time.perf_counter() - started, **extra}
        (OUT / 'status.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
        print(json.dumps(value), flush=True)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = ROOT / 'checkpoints/beat' / pilot.PILOT / 'model/ckpt_e004.tar'
        audit = json.loads((BASE / 'checkpoint_audit.json').read_text())
        expected = next(x['sha256'] for x in audit['files'] if x['name'] == checkpoint.name)
        assert file_hash(checkpoint) == expected and pilot.code_fingerprint() == audit['training_code_sha256']
        source = torch.load(checkpoint, map_location='cpu')
        config, weights = source['config'], source['encoder']
        del source; gc.collect()
        validate_training_logic_checkpoint(config)
        opt = SimpleNamespace(**config)
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device('cuda:0'), 'test', False, False
        opt.mean_pose_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'train') + '/'
        opt.train_data_path = opt.mean_pose_path
        opt.val_data_path = str(ROOT / 'data/BEAT/beat_cache' / pilot.CACHE / 'val') + '/'
        opt.new_cache = opt.rebuild_motion_cache = False
        opt.gradient_diagnostics_every = 0
        opt.batch_size, opt.grad_accum_steps = BATCH, 1
        assert (opt.fm_prefix_frames, opt.fm_future_lookahead_frames, opt.n_poses) == (20, 4, 34)
        assert (opt.fm_solver, opt.fm_sample_steps, opt.lr) == ('rk4', 50, .0002)
        assert (opt.fm_prefix_unconditional_prob, opt.fm_prefix_context_noise_std) == (.2, .02)
        assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) == (0, 0, 0)
        datasets = {split: BeatDataset(opt, split, build_cache=False) for split in ('train', 'val')}
        for split, data in datasets.items():
            root = Path(getattr(opt, split + '_data_path'))
            assert validate_axis_angle_stats(root) == config['axis_angle_stats_id']
            manifest = json.loads((root / 'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
            assert manifest['cache_id'] == config['motion_cache_ids'][split]
        assert (len(datasets['train']), len(datasets['val'])) == (38468, 4609)
        chains = {'train': choose_chains(datasets['train'], 'train', TRAIN_STARTS, 9),
                  'val': choose_chains(datasets['val'], 'val', VAL_STARTS, 6)}
        schedule = []
        shuffle = np.random.default_rng(20260924)
        for _ in range(8):
            order = shuffle.permutation(64)
            schedule.extend([order[i:i + BATCH].tolist() for i in range(0, 64, BATCH)])
        train_rows = train_history_rows(chains['train'], 'train')
        provenance = {split: [{'start': c['start'], 'indices': c['indices']} for c in values]
                      for split, values in chains.items()}
        save('protocol.json', {'scope': 'Paired 64-update tiny-data adaptation screen; frozen v5 generated gesture history, not online own-policy training or full-data pilot.',
             'checkpoint_sha256': expected, 'model_initialization': 'Both arms start from identical v5 E4 weights; fresh identical Adam; original optimizer NOT resumed.',
             'source_code_sha256': pilot.code_fingerprint(), 'chains': provenance, 'schedule': schedule,
             'steps': STEPS, 'effective_batch': BATCH, 'lr': opt.lr, 'sampling_seeds': SEEDS,
             'history_source': 'Only train split, frozen E4, pure closed-loop 8 previous windows. Never validation captures.',
             'only_intervention': 'Known gesture base: noisy GT vs frozen generated train history with same noise. Face prefix/mask/unconditional ratio unchanged.',
             'precision': 'FP32 deterministic TF32 off', 'solver': 'RK4 50', 'postprocessing': False,
             'weights_saved': False, 'no_long_training': True})
        stats = {'stats__axis_angle_mean.npy': datasets['train'].mean_pose_axis_angle,
                 'stats__axis_angle_std.npy': datasets['train'].std_pose_axis_angle,
                 'stats__facial52__json_std.npy': datasets['train'].std_facial}
        def construct():
            torch.manual_seed(2468)
            model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                no_eff=opt.no_eff, pe_type=opt.PE)
            model.load_state_dict(weights, strict=True)
            return model.to(opt.device)
        model = construct().eval()
        initial_hash = state_hash(model)
        sampler = FlowMatching(opt)
        def sample(model, rows, previous, seed):
            data, cond, _ = batch(rows, opt.device)
            prefix = intervention(data[1], previous, 'rolling')
            torch.manual_seed(seed)
            kwargs = {'audio_emb': data[0], 'person_id': data[2], 'length': torch.full((len(rows),),34,device=opt.device,dtype=torch.long),
                      'add_cond': cond, 'pe_type': opt.PE, 'y': prefix}
            result = sampler.sample_with_inpaint(model, data[1].shape, kwargs, prefix, progress=False, device=opt.device)
            assert torch.isfinite(result).all() and not result.requires_grad
            known = prefix['outpainting_mask']
            torch.testing.assert_close(result[known], prefix['gt'][known], atol=0, rtol=0)
            return result, data[1], tensor_hash(torch.cuda.get_rng_state())
        previous = None
        histories = []
        status('GENERATING_TRAIN_HISTORY', unique_training_targets=64)
        for offset in range(8):
            previous, _, _ = sample(model, [c['rows'][offset] for c in chains['train']], previous, 700000 + offset)
            histories.append(previous.cpu())
            status('GENERATING_TRAIN_HISTORY', previous_windows_per_chain=offset + 1)
        history = torch.cat(histories)
        torch.save({'split': 'train', 'provenance': provenance['train'], 'previous_raw': history,
                    'checkpoint_sha256': expected}, OUT / 'frozen_train_history.pt')
        assert state_hash(model) == initial_hash
        history_hash = tensor_hash(history)
        arrays, pairing, generation_rng = {}, [], {}
        summary = {'arms': {}, 'initial_weights_sha256': initial_hash, 'checkpoint_sha256': expected,
                   'unique_train_targets': 64, 'unique_scored_val_frames': 200,
                   'paired_scored_val_frames_across_seeds': 400, 'new_validation_selection': provenance['val']}
        def evaluate(model, label):
            model.eval(); before = state_hash(model); rows = []
            for seed in SEEDS:
                prev = None; outputs = []; targets = []
                for offset in range(6):
                    prev, target, rng = sample(model, [c['rows'][offset] for c in chains['val']], prev, seed + offset * 100003)
                    if label == 'unmodified': generation_rng[(seed, offset)] = rng
                    assert generation_rng[(seed, offset)] == rng
                    outputs.append(prev.cpu().numpy()); targets.append(target.cpu().numpy())
                pred, target = np.stack(outputs), np.stack(targets)
                arrays[f'{label}__{seed}'] = pred; arrays['target'] = target
                for chain, selected in enumerate(chains['val']):
                    values = extra_metrics(pred[1:, chain], target[1:, chain], stats)
                    values.update(grouped_metrics(pred[1:, chain], target[1:, chain], stats))
                    rows.append({'seed': seed, 'chain_start': selected['start'], 'metrics': values})
                status('EVALUATING', arm=label, seed=seed)
            pred = np.concatenate([arrays[f'{label}__{s}'][1:].reshape(-1,34,192) for s in SEEDS])
            target = np.concatenate([arrays['target'][1:].reshape(-1,34,192)] * len(SEEDS))
            values = extra_metrics(pred, target, stats); values.update(grouped_metrics(pred, target, stats))
            assert state_hash(model) == before
            result = {'rows': rows, 'aggregate': values, 'weights_sha256': before}
            save(label + '_evaluation.json', result)
            return result
        summary['arms']['unmodified'] = evaluate(model, 'unmodified')
        del model, previous; gc.collect(); torch.cuda.empty_cache()
        for arm in ('gt_history', 'generated_gesture_history'):
            model = construct()
            assert state_hash(model) == initial_hash
            trainer = DDPMTrainer_beat.__new__(DDPMTrainer_beat)
            trainer.opt, trainer.device, trainer.epoch = opt, opt.device, 4
            trainer.encoder, trainer.diffusion = model, FlowMatching(opt)
            trainer.mse_criterion = torch.nn.MSELoss(reduction='none')
            trainer.axis_angle_mean = torch.from_numpy(stats['stats__axis_angle_mean.npy']).float()
            trainer.axis_angle_std = torch.from_numpy(stats['stats__axis_angle_std.npy']).float().clamp_min(.01)
            trainer.face_std = stats['stats__facial52__json_std.npy']
            trainer.opt_encoder = torch.optim.Adam(model.parameters(), lr=opt.lr)
            status('TRAINING', arm=arm, bounded_steps=STEPS)
            for step, ids in enumerate(schedule):
                model.train()
                data, cond, trainer.in_sem = batch([train_rows[i] for i in ids], opt.device)
                torch.manual_seed(100000 + step)
                prefix = history_condition(data[1], history[ids].to(opt.device), arm == 'generated_gesture_history')
                paired = tensor_hash(prefix['outpainting_mask'], prefix['gt'][...,141:], torch.cuda.get_rng_state())
                trainer.forward(data, add_cond=cond, inpaint_dict=prefix)
                paired += tensor_hash(trainer.fm_training_times, torch.cuda.get_rng_state())
                if arm == 'gt_history': pairing.append(paired)
                assert pairing[step] == paired, 'RNG/mask/face mismatch; cannot interpret a paired trial'
                logs = trainer.update()
                assert all(np.isfinite(v) for v in logs.values())
                assert all(torch.isfinite(p).all() for p in model.parameters())
                with (OUT / (arm + '_training.jsonl')).open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps({'step': step + 1, 'paired_rng_mask_face_sha256': paired, 'losses': logs}) + '\n')
                if (step + 1) % 16 == 0 or step == 0:
                    status('TRAINING', arm=arm, step=step + 1, loss=logs['final_loss'])
            assert sorted({int(v['step']) for v in trainer.opt_encoder.state.values()}) == [STEPS]
            assert tensor_hash(history) == history_hash
            model.zero_grad(set_to_none=True)
            summary['arms'][arm] = evaluate(model, arm)
            del trainer, model, data, cond, prefix; gc.collect(); torch.cuda.empty_cache()
        assert file_hash(checkpoint) == expected and pilot.code_fingerprint() == audit['training_code_sha256']
        np.savez_compressed(OUT / 'outputs.npz', **arrays)
        summary.update(status='BOUNDED_SCREEN_COMPLETE_NOT_PILOT_APPROVAL', training_steps_per_arm=STEPS,
            training_and_generation_rng_paired=True, train_history_unchanged=True,
            seconds=time.perf_counter() - started, limitations='One pretrained initialization; tiny reused training subset; frozen/off-policy gesture histories; four new selected val chains and two noise seeds. No generalization significance or full-training conclusion.')
        save('summary.json', summary)
        status('COMPLETE', metrics={arm: result['aggregate'] for arm,result in summary['arms'].items()})
    except Exception as error:
        status('FAILED', error=repr(error)); raise


if __name__ == '__main__': main()
