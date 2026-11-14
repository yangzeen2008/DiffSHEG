"""Prepare, verify, or explicitly run the E9 expression-to-gesture ablation."""
from __future__ import annotations

import argparse
import hashlib
import math
import os
from pathlib import Path
import random
import secrets
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

from assets import official_e9_rolling as rolling
from assets.e582_expression_input_ablation_v1 import load_experimental_class, method_unit
from assets.run_e9_solver_comparison import nested_tensor_hash
from utils.c010_auxiliary_bundle_prepare_v1 import select_backward_scalar

ARMS = ('enabled', 'zero')
TRAIN = rolling.CACHE / 'train'
PROTOCOL = ROOT / 'paper-workbench/records/2026-11-14-e9-expression-to-gesture-ablation-protocol.md'
PANEL_SHA = '332b03f7c5f8f2a7c8a2bfecf2ec8126ac88ea6b15e4f900e7e7d593e3a2b1d5'
E9_SHA = '7c612e00018656b90f32c64b178fe323d1150b253251a93f4c5748c8399cd9f9'
ENCODER_SHA = '47bc45d1239f97097b6f9ad403f9591dddd25c24b2668b1f093a88f028200be5'
ADAM_SHA = 'a085aef7d5964e55a63adbe70a016fe99796b411f457c75fb373b8abb4231799'
ORDERS_SHA = '33fd348a0734f2b52b354239955f65eb768f2c9a713fae44c0b84ade1372947a'
SAMPLE_COUNT, BATCH, ACCUM = 38468, 128, 2
EPOCHS = range(10, 15)
MICROBATCHES, UPDATES = 1505, 755
LIMITS = {'verify': 420, 'train': 2700, 'generate': 900, 'score': 120}
GIB = 1 << 30
MIN_HOST, MIN_CUDA, CUDA_ALLOCATOR = 12 * GIB, 9 * GIB, 9 * GIB
TRAIN_MANIFESTS = {
    'bvh_rot_cache_len34_stride10/motion_manifest.json': 'edba395e2aa9154cbdc29fce649ae98dcc7fa4ceca53da525a9b34e05397d716',
    'aud_feat_cache/hubert_large_ls960_ft/manifest.json': '9632d923e9c62d05973aea6840d7c1cd7e64a40819a8b4a905f595db4251d993',
}
read, write, sha, require = rolling.read, rolling.write, rolling.sha, rolling.require


def load_checkpoint(path, torch):
    return torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)


def make_orders(torch):
    orders = np.stack([torch.randperm(SAMPLE_COUNT, generator=torch.Generator().manual_seed(620925 + e)).numpy()
                       for e in EPOCHS]).astype('<i4')
    require(hashlib.sha256(orders.tobytes()).hexdigest() == ORDERS_SHA, 'Frozen training order mismatch')
    return orders


def prepare(output):
    panel = rolling.OUT / 'protocol.json'
    require(sha(panel) == PANEL_SHA and sha(rolling.E9) == E9_SHA, 'Frozen E9/panel identity')
    method_unit()
    original = read(panel)
    paths = [ROOT / name for name in original['source_hashes']]
    paths += [Path(__file__).resolve(), PROTOCOL, ROOT / 'assets/e582_expression_input_ablation_v1.py',
              ROOT / 'utils/c010_auxiliary_bundle_prepare_v1.py', TRAIN / 'temporal_alignment_manifest.json',
              TRAIN / 'axis_angle_stats_manifest.json', TRAIN / 'axis_angle_mean.npy', TRAIN / 'axis_angle_std.npy',
              TRAIN / 'facial52/json_mean.npy', TRAIN / 'facial52/json_std.npy']
    fixed = {str((TRAIN / name).relative_to(ROOT).as_posix()): digest for name, digest in TRAIN_MANIFESTS.items()}
    inputs = {str((rolling.OUT / name).relative_to(ROOT).as_posix()): original[key]
              for name, key in [('conditions.npz', 'conditions_sha256'), ('score_reference.npz', 'reference_sha256')]}
    rolling.check_bindings({**fixed, **inputs})
    output.mkdir(exist_ok=False)
    write(output / 'plan.json', {'status': 'FROZEN_FOR_ZERO_UPDATE_VERIFICATION', 'arms': list(ARMS),
          'source_and_metadata_sha256': {**rolling.bindings(paths), **fixed,
                                         panel.relative_to(ROOT).as_posix(): PANEL_SHA},
          'evaluation_inputs_sha256': inputs,
          'parent_sha256': E9_SHA, 'encoder_sha256': ENCODER_SHA, 'adam_sha256': ADAM_SHA,
          'orders_sha256': ORDERS_SHA, 'updates_per_arm': UPDATES, 'microbatches_per_arm': MICROBATCHES,
          'window_calls_per_arm_with_replay': 6600, 'seeds': list(rolling.SEEDS), 'wall_seconds_per_phase': LIMITS,
          'minimum_host_bytes': MIN_HOST, 'minimum_cuda_bytes': MIN_CUDA, 'cuda_allocator_bytes': CUDA_ALLOCATOR})


def check_plan(path, expected=None):
    if expected is not None:
        require(sha(path) == expected, 'Plan changed')
    plan = read(path)
    require(plan['status'] == 'FROZEN_FOR_ZERO_UPDATE_VERIFICATION' and plan['arms'] == list(ARMS)
            and plan['parent_sha256'] == E9_SHA and plan['orders_sha256'] == ORDERS_SHA, 'Frozen plan identity')
    rolling.check_bindings(plan['source_and_metadata_sha256'])
    return plan


def device_setup(torch, train_capacity=True):
    import psutil

    device = torch.device('cuda:0')
    avail = psutil.virtual_memory().available
    free, total = torch.cuda.mem_get_info(device)
    require(avail >= MIN_HOST and free >= (MIN_CUDA if train_capacity else 6 * GIB),
            f'Insufficient resources: host {avail/GIB:.2f} GiB, CUDA {free/GIB:.2f} GiB free')
    torch.cuda.set_per_process_memory_fraction((CUDA_ALLOCATOR if train_capacity else 4 * GIB) / total, device)
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return device


def seed(torch, device, value):
    random.seed(value)
    np.random.seed(value)
    torch.default_generator.manual_seed(value)
    with torch.cuda.device(device):
        torch.cuda.manual_seed(value)


def rng_digest(torch, device):
    digest = hashlib.sha256()
    for array in (np.random.get_state()[1], torch.get_rng_state().numpy(), torch.cuda.get_rng_state(device).numpy()):
        digest.update(array.tobytes())
    digest.update(repr(random.getstate()).encode())
    meta = np.random.get_state()
    digest.update(repr((meta[0], *meta[2:])).encode())
    return digest.hexdigest()


def build_model(torch, device, checkpoint, arm):
    opt = SimpleNamespace(**checkpoint['config'])
    require(opt.flow_matching and opt.fm_expression_condition == 'x0' and opt.fm_prefix_frames == 20
            and opt.fm_future_lookahead_frames == 4 and opt.fm_prefix_unconditional_prob == .2
            and opt.fm_prefix_context_noise_std == .02 and opt.gradient_diagnostics_every == 0, 'E9 config')
    opt.device, opt.mode = device, 'eval'
    opt.train_data_path = opt.mean_pose_path = str(TRAIN) + os.sep
    opt.new_cache = opt.rebuild_motion_cache = False
    model_type = load_experimental_class()
    model = model_type(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
                       aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
                       num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
                       no_eff=opt.no_eff, pe_type=opt.PE)
    model.experimental_expression_route = arm
    model.load_state_dict(checkpoint['encoder'], strict=True)
    return model.to(device), opt


def restore_training(torch, device, arm):
    from datasets.beat import BeatDataset
    from trainers.ddpm_beat_trainer import DDPMTrainer_beat

    require(sha(rolling.E9) == E9_SHA, 'Parent checkpoint changed')
    parent = load_checkpoint(rolling.E9, torch)
    require(parent['ep'] == 9 and parent['total_it'] == 3010, 'E9 epoch/microbatch identity')
    seed(torch, device, 1234)
    model, opt = build_model(torch, device, parent, arm)
    dataset = BeatDataset(opt, 'train', build_cache=False)
    require(len(dataset) == SAMPLE_COUNT and dataset.motion_cache_id == 'aca2e0b895c84e839f2f08754ceaf7d2', 'Training cache identity')
    trainer = DDPMTrainer_beat(opt, model, eval_model=None)
    optimizer = trainer.opt_encoder = torch.optim.Adam(model.parameters(), lr=opt.lr)
    optimizer.load_state_dict(parent['opt_encoder'])
    require(nested_tensor_hash(model.state_dict(), torch) == ENCODER_SHA
            and nested_tensor_hash(optimizer.state_dict(), torch) == ADAM_SHA, 'Restored encoder or Adam differs')
    require(len(optimizer.state) == 552 and {int(v['step']) for v in optimizer.state.values()} == {1510}, 'Adam1510 identity')
    moment_sha = nested_tensor_hash(optimizer.state_dict()['state'], torch)
    for group in optimizer.param_groups:
        group['lr'] = 2e-5
    require(nested_tensor_hash(optimizer.state_dict()['state'], torch) == moment_sha, 'Moments changed with LR')
    layout = [(name, list(p.shape), str(p.dtype), p.requires_grad) for name, p in model.named_parameters()]
    require(all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters()), 'Expected full FP32 trainable model')
    require([id(p) for group in optimizer.param_groups for p in group['params']] == [id(p) for p in model.parameters()],
            'Optimizer parameter order')
    trainer.axis_angle_mean = torch.as_tensor(dataset.mean_pose_axis_angle, device=device, dtype=torch.float32)
    trainer.axis_angle_std = torch.as_tensor(np.maximum(dataset.std_pose_axis_angle, .01), device=device, dtype=torch.float32)
    original_loss = trainer.backward_G

    def checked_loss():
        logs = original_loss()
        require(select_backward_scalar(trainer.loss_terms, trainer.final_loss, 'A_nine') is trainer.final_loss,
                'Original nine-loss closure')
        return logs

    trainer.backward_G = checked_loss
    trainer.opt.mode = 'train'
    trainer.train_mode()
    trainer.zero_grad([optimizer])
    anchor = {'encoder_sha256': ENCODER_SHA, 'adam_sha256': ADAM_SHA, 'moments_sha256': moment_sha,
              'layout_sha256': nested_tensor_hash(layout, torch), 'rng_after_restore': rng_digest(torch, device)}
    return trainer, dataset, anchor


def backward_microbatch(torch, device, trainer, dataset, order, epoch, index, updates_allowed):
    from utils.training_safety import accumulation_batch_plan

    rows = order[index * BATCH:(index + 1) * BATCH].tolist()
    batch = torch.utils.data.default_collate([dataset[row] for row in rows])
    seed(torch, device, 720925 + epoch * 1000 + index)
    motion = torch.cat((batch['pose_axis_angle'], batch['facial']), -1)
    trainer.in_sem = batch['sem'].to(device)
    trainer.forward([batch['aud_feat'], motion, trainer.one_hot(batch['id'], trainer.opt.speaker_dim)],
                    add_cond={'pretrain_aud_feat': batch['pretrain_aud_feat'].to(device)}, inpaint_dict={})
    divisor, step = accumulation_batch_plan(index, SAMPLE_COUNT, BATCH, ACCUM, len(rows))
    logs = trainer.update(loss_divisor=divisor, step_optimizer=step and updates_allowed)
    torch.cuda.synchronize(device)
    draws = [rng_digest(torch, device), trainer.fm_training_times, trainer.fm_prefix_condition['outpainting_mask']]
    return logs, int(step and updates_allowed), nested_tensor_hash(draws, torch)


def capture_port(torch, model, kwargs, x):
    records = []
    handle = model.encoder_ges.register_forward_pre_hook(lambda _m, args: records.append(args[2].detach().clone()))
    try:
        result = model(x, **kwargs)
    finally:
        handle.remove()
    require(len(records) == 1, 'Exactly one handoff to the gesture branch')
    return records[0], result


def verify_port(torch, trainer, dataset, device):
    from models.transformer import UniDiffuser

    model, opt = trainer.encoder, trainer.opt
    batch = torch.utils.data.default_collate([dataset[23047], dataset[24931]])
    motion = torch.cat((batch['pose_axis_angle'], batch['facial']), -1).to(device)
    seed(torch, device, 1234)
    x = .5 * (motion + torch.randn_like(motion))
    opt_mode, route = opt.mode, model.experimental_expression_route
    opt.mode = 'test'
    model.eval()
    try:
        with torch.no_grad():
            for known in (0, 20):
                target = torch.zeros_like(motion)
                target[:, :known] = motion[:, :known]
                mask = torch.zeros_like(target, dtype=torch.bool)
                mask[:, :known] = True
                kwargs = {'timesteps': torch.full((2,), 500., device=device), 'audio_emb': batch['aud_feat'].to(device),
                          'length': torch.full((2,), 34, dtype=torch.long, device=device),
                          'person_id': trainer.one_hot(batch['id'], opt.speaker_dim).to(device),
                          'add_cond': {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(device)},
                          'pe_type': opt.PE, 'y': {'gt': target, 'outpainting_mask': mask}}
                seed(torch, device, 1234)
                model._forward_impl = UniDiffuser._forward_impl.__get__(model)
                try:
                    original = capture_port(torch, model, kwargs, x)
                finally:
                    del model._forward_impl
                seed(torch, device, 1234)
                model.experimental_expression_route = 'enabled'
                enabled = capture_port(torch, model, kwargs, x)
                seed(torch, device, 1234)
                model.experimental_expression_route = 'zero'
                zero = capture_port(torch, model, kwargs, x)
                require(all(torch.equal(a, b) for a, b in zip(original, enabled)), 'Enabled differs from production')
                require(torch.equal(enabled[0][..., :-51], zero[0][..., :-51])
                        and torch.count_nonzero(zero[0][..., -51:]).item() == 0
                        and torch.count_nonzero(enabled[0][..., -51:]).item() > 0
                        and not torch.equal(enabled[1][..., :141], zero[1][..., :141])
                        and torch.equal(enabled[1][..., 141:], zero[1][..., 141:]), 'Only the live 51-channel handoff may change')
                require(torch.equal(enabled[0][:, :known, -51:], target[:, :known, 141:]), 'Known expression history')
    finally:
        model.experimental_expression_route = route
        opt.mode = opt_mode
        model.train()


def train_or_verify(torch, device, run, arm, plan_sha, verify):
    orders = make_orders(torch)
    trainer, dataset, anchor = restore_training(torch, device, arm)
    if arm == 'zero':
        earlier = read(run / f'{"verify" if verify else "train"}_enabled.json')
        require(earlier['plan_sha256'] == plan_sha and earlier['anchor'] == anchor, 'Paired restoration mismatch')
    if verify:
        def block_step(_):
            raise RuntimeError('Optimizer steps are disabled during verification')
        trainer.step = block_step
        verify_port(torch, trainer, dataset, device)
    updates, forwards = 0, 0
    ledger = []
    schedule = EPOCHS[:1] if verify else EPOCHS
    for epoch in schedule:
        trainer.epoch = epoch
        draws = []
        for index in range(2 if verify else 301):
            losses, step, draw_sha = backward_microbatch(torch, device, trainer, dataset, orders[epoch - 10],
                                                        epoch, index, updates_allowed=not verify)
            forwards += 1
            updates += step
            draws.append(draw_sha)
        ledger.append(draws)
        print(f'{arm} epoch {epoch}: {forwards} microbatches, {updates} updates; final loss {losses["final_loss"]:.7g}', flush=True)
    if verify:
        from utils.training_safety import require_finite_loss
        require_finite_loss(trainer.final_loss)
        trainer.clip_norm([trainer.encoder])
        grads = [p.grad for p in trainer.encoder.parameters() if p.grad is not None]
        require(len(grads) == 552 and any(torch.count_nonzero(g).item() for g in grads), 'Full-model finite backward required')
        params = dict(trainer.encoder.named_parameters())
        original = load_checkpoint(rolling.E9, torch)
        require(all(torch.equal(p.detach().cpu(), original['encoder'][name]) for name, p in params.items()), 'Parameters changed')
        require(nested_tensor_hash(trainer.opt_encoder.state_dict()['state'], torch) == anchor['moments_sha256'], 'Adam changed')
        require(updates == 0 and forwards == 2, 'Verification budget')
    else:
        require(updates == UPDATES and forwards == MICROBATCHES
                and {int(v['step']) for v in trainer.opt_encoder.state.values()} == {2265}, 'Incomplete fixed counter')
    if arm == 'zero':
        require(earlier['random_schedule'] == ledger, 'Actual paired random schedules differ')
    require(sha(rolling.E9) == E9_SHA, 'E9 changed during run')
    report = {'arm': arm, 'plan_sha256': plan_sha, 'anchor': anchor, 'updates': updates,
              'training_microbatches': forwards, 'random_schedule': ledger,
              'peak_allocated_mib': torch.cuda.max_memory_allocated() / (1 << 20),
              'peak_reserved_mib': torch.cuda.max_memory_reserved() / (1 << 20)}
    if not verify:
        endpoint = run / f'{arm}_e014.tar'
        temp = endpoint.with_suffix('.tmp')
        torch.save({'encoder': trainer.encoder.state_dict(), 'opt_encoder': trainer.opt_encoder.state_dict(),
                    'ep': 14, 'updates': updates, 'arm': arm, 'config': load_checkpoint(rolling.E9, torch)['config']}, temp)
        temp.rename(endpoint)
        report['endpoint_sha256'] = sha(endpoint)
    write(run / f'{"verify" if verify else "train"}_{arm}.json', report)


def generate(torch, device, run, arm, plan_sha, verify=False):
    from models.flow_matching import FlowMatching

    if verify:
        path = rolling.E9
        require(sha(path) == E9_SHA, 'Probe parent identity')
    else:
        trained = read(run / f'train_{arm}.json')
        path = run / f'{arm}_e014.tar'
        require(trained['updates'] == UPDATES and trained['arm'] == arm and trained['plan_sha256'] == plan_sha
                and trained['endpoint_sha256'] == sha(path), 'Completed fixed endpoint identity')
    checkpoint = load_checkpoint(path, torch)
    require(verify or (checkpoint['arm'], checkpoint['ep'], checkpoint['updates']) == (arm, 14, UPDATES), 'Endpoint metadata')
    model, opt = build_model(torch, device, checkpoint, arm)
    expected = nested_tensor_hash(checkpoint['encoder'], torch)
    del checkpoint
    require(nested_tensor_hash(model.state_dict(), torch) == expected, 'Loaded generation encoder')
    model.eval().requires_grad_(False)
    diffusion = FlowMatching(opt)
    require((diffusion.solver, diffusion.sample_steps, diffusion.transition_blend, diffusion.rotation_speed_limit_deg,
             diffusion.rotation_smoothing_strength, diffusion.rotation_repair_joints) == ('rk4', 50, 0, 0, 0, ''), 'Frozen sampler')
    panel = read(rolling.OUT / 'protocol.json')
    require(sha(rolling.OUT / 'conditions.npz') == panel['conditions_sha256'], 'Generation conditions changed')
    with np.load(rolling.OUT / 'conditions.npz', allow_pickle=False) as bank:
        mel, hubert, speaker = [torch.from_numpy(bank[key]).to(device) for key in ('mel', 'hubert', 'speaker')]
    person = torch.nn.functional.one_hot(speaker, 30).float()
    ncalls = 0

    def count(_model, _args):
        nonlocal ncalls
        ncalls += 1

    def sample(wi, seed_base, previous):
        seed(torch, device, seed_base + wi)
        known = torch.zeros((4, 34, 192), device=device)
        mask = torch.zeros_like(known, dtype=torch.bool)
        if previous is not None:
            known[:, :20] = previous[:, 10:30]
            mask[:, :20] = True
        condition = {'gt': known, 'outpainting_mask': mask}
        before = ncalls
        with torch.no_grad():
            pred = diffusion.sample_with_inpaint(model, tuple(known.shape), model_kwargs={
                'audio_emb': mel[:, wi], 'length': torch.full((4,), 34, dtype=torch.long, device=device),
                'person_id': person, 'add_cond': {'pretrain_aud_feat': hubert[:, wi]}, 'y': condition, 'pe_type': opt.PE},
                inpaint_dict=condition, progress=False, device=device)
        require(ncalls - before == 200 and pred.shape == known.shape and pred.dtype == torch.float32
                and torch.isfinite(pred).all().item(), 'One valid 200-call window')
        require(previous is None or torch.equal(pred[:, :20], known[:, :20]), 'Own-history prefix mismatch')
        return pred

    hook = model.register_forward_pre_hook(count)
    batches = []
    try:
        for base in rolling.SEEDS[:1] if verify else rolling.SEEDS:
            sequence, previous = [], None
            for wi in range(2 if verify else rolling.WINDOWS):
                previous = sample(wi, base, previous)
                sequence.append(previous.cpu().numpy())
            batches.append(np.stack(sequence, axis=1))
        replay = sample(0, rolling.SEEDS[0], None).cpu().numpy()
        np.testing.assert_array_equal(replay, batches[0][:, 0])
    finally:
        hook.remove()
    require(ncalls == (600 if verify else 6600) and nested_tensor_hash(model.state_dict(), torch) == expected,
            'Generation count or state changed')
    report = {'arm': arm, 'plan_sha256': plan_sha, 'root_calls': ncalls, 'cold_replay_equal': True,
              'encoder_sha256': expected, 'training_updates': 0}
    if not verify:
        windows = np.stack(batches)
        rolling.join_windows(windows, 'e9')
        path = run / f'{arm}_windows.npy'
        np.save(path, windows, allow_pickle=False)
        report['windows_sha256'] = sha(path)
    write(run / f'{"verify_generate" if verify else "generate"}_{arm}.json', report)


def source_metrics(row):
    pose, face = row['statistics']['pose'], row['statistics']['face']
    arm = row['dynamics']['pose']['arm']
    return {'arm_pose_rms_deg': pose['arm']['pose_rms_deg'], 'finger_pose_rms_deg': pose['finger']['pose_rms_deg'],
            'arm_interior_jerk_error': arm['interior_jerk']['matched_error_rms'],
            'arm_seam_jerk_error': arm['seam_jerk']['matched_error_rms'],
            'arm_amplitude_deviation_deg': arm['amplitude']['absolute_rms_deviation_from_gt'],
            'mouth_jaw_mse': face['mouth_jaw']['rmse'] ** 2, 'face_rmse': face['all']['rmse']}


def compare_sources(on, off):
    require(len(on) == len(off) == 4, 'Four source pairs required')
    rows = []
    for a, b in zip(on, off):
        require((a['clip'], a['speaker_id']) == (b['clip'], b['speaker_id']), 'Source pairing mismatch')
        enabled, zero = [source_metrics(arm['pooled_seeds']['full']) for arm in (a, b)]
        require(all(math.isfinite(v) and v >= 0 for v in (*enabled.values(), *zero.values())), 'Finite scores required')
        rows.append({'clip': a['clip'], 'speaker_id': a['speaker_id'], 'enabled': enabled, 'zero': zero,
                     'enabled_minus_zero': {k: enabled[k] - zero[k] for k in enabled}})
    require(len({r['clip'] for r in rows}) == 4 and sorted(r['speaker_id'] for r in rows) == [1, 1, 3, 3], 'Frozen speaker balance')
    means = {arm: {k: math.fsum(r[arm][k] for r in rows) / 4 for k in rows[0][arm]} for arm in ARMS}
    primary = 'arm_pose_rms_deg'
    reduction = 1 - means['enabled'][primary] / means['zero'][primary] if means['zero'][primary] > 0 else None
    wins = [r for r in rows if r['enabled_minus_zero'][primary] < 0]
    primary_pass = reduction is not None and reduction >= .05 and len(wins) >= 3 and {r['speaker_id'] for r in wins} == {1, 3}
    guardrails = {k: means['enabled'][k] <= means['zero'][k] for k in means['enabled'] if k != primary}
    status = ('SUPPORTED_ON_FROZEN_PANEL' if all(guardrails.values()) else 'TRADEOFF') if primary_pass else 'PRIMARY_NOT_SUPPORTED'
    return {'status': status, 'primary_pass': primary_pass, 'relative_reduction': reduction,
            'source_wins': len(wins), 'guardrails_pass': guardrails, 'source_equal_means': means, 'pairs': rows}


def score(run, plan_sha):
    stage = {}
    for arm in ARMS:
        receipt = read(run / f'generate_{arm}.json')
        path = run / f'{arm}_windows.npy'
        require(receipt['plan_sha256'] == plan_sha and receipt['arm'] == arm and receipt['root_calls'] == 6600
                and receipt['windows_sha256'] == sha(path), 'Both complete outputs required before labels')
        stage[arm] = np.load(path, allow_pickle=False)
        require(stage[arm].shape == (2, 4, 16, 34, 192) and stage[arm].dtype == np.float32
                and np.isfinite(stage[arm]).all(), 'Complete finite output bank')
    panel = read(rolling.OUT / 'protocol.json')
    require(sha(rolling.OUT / 'score_reference.npz') == panel['reference_sha256'], 'Scoring reference changed')
    arms = {}
    with np.load(rolling.OUT / 'score_reference.npz', allow_pickle=False) as bank:
        gt = bank['aa'].reshape(4, 180, 47, 3)
        for arm in ARMS:
            value = rolling.join_windows(stage[arm], 'e9').astype(np.float64)
            aa = value[..., :141] * bank['e9_aa_std'] + bank['e9_aa_mean']
            face = value[..., 141:] * bank['e9_face_std'] + bank['e9_face_mean']
            arms[arm] = rolling.score_physical(aa.reshape(2, 4, 180, 47, 3), face, gt, bank['face'], panel['sources'])
    decision = compare_sources(*(arms[a]['per_source'] for a in ARMS))
    write(run / 'metrics.json', {'plan_sha256': plan_sha, 'models': arms, 'decision': decision})


def launch(plan, run, verify):
    plan_sha = sha(plan)
    check_plan(plan, plan_sha)
    if not verify:
        require_verification(plan, plan_sha)
    run.mkdir(exist_ok=False)
    token = secrets.token_hex(24)
    invocation = {'plan_sha256': plan_sha, 'phase': 'verify' if verify else 'run', 'launcher_token': token}
    write(run / 'invocation.json', invocation)
    env = {**os.environ, 'DIFFSHEG_EDGE_LAUNCH_TOKEN': token}
    phases = ([(f'verify_{arm}', 'verify', arm) for arm in ARMS]
              + [(f'verify_generate_{arm}', 'verify_generate', arm) for arm in ARMS]) if verify else (
        [(f'train_{arm}', 'train', arm) for arm in ARMS] + [(f'generate_{arm}', 'generate', arm) for arm in ARMS]
        + [('score', 'score', 'enabled')])
    started = time.monotonic()
    for name, phase, arm in phases:
        cap = LIMITS['verify' if phase == 'verify_generate' else phase]
        cmd = [sys.executable, str(Path(__file__).resolve()), 'worker', '--directory', str(run), '--plan', str(plan),
               '--plan-sha', plan_sha, '--worker-phase', phase, '--arm', arm]
        with (run / f'{name}.log').open('x', encoding='utf-8') as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=cap, check=True)
        print(f'{name} passed', flush=True)
    if verify:
        write(plan.parent / 'verification.json', {'status': 'PASS_ZERO_UPDATE', 'plan_sha256': plan_sha,
            'run': str(run), 'wall_seconds': time.monotonic() - started,
            'receipt_hashes': {f'{name}.json': sha(run / f'{name}.json') for name, _, _ in phases}})
    else:
        write(run / 'completion.json', {'status': 'COMPLETE', 'plan_sha256': plan_sha,
            'metrics_sha256': sha(run / 'metrics.json'), 'wall_seconds': time.monotonic() - started})


def require_verification(plan, plan_sha):
    receipt = read(plan.parent / 'verification.json')
    require(receipt['status'] == 'PASS_ZERO_UPDATE' and receipt['plan_sha256'] == plan_sha, 'Verified plan required')
    for name, digest in receipt['receipt_hashes'].items():
        require(sha(Path(receipt['run']) / name) == digest, f'Acceptance receipt changed: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'verify', 'run', 'worker'))
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-sha')
    parser.add_argument('--worker-phase', choices=('verify', 'verify_generate', 'train', 'generate', 'score'))
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.phase == 'prepare':
        prepare(directory)
        return
    if args.plan is None:
        parser.error('This phase requires --plan')
    plan = args.plan.resolve()
    if args.phase in ('verify', 'run'):
        launch(plan, directory, verify=args.phase == 'verify')
        return
    if not all((args.plan_sha, args.worker_phase, args.arm)):
        parser.error('Worker requires bound plan hash, phase, and arm')
    verification = args.worker_phase in ('verify', 'verify_generate')
    invocation = read(directory / 'invocation.json')
    token = os.environ.pop('DIFFSHEG_EDGE_LAUNCH_TOKEN', None)
    require(token is not None and invocation == {'plan_sha256': args.plan_sha, 'phase': 'verify' if verification else 'run',
                                                  'launcher_token': token}, 'Expected worker from matching launcher')
    check_plan(plan, args.plan_sha)
    if not verification:
        require_verification(plan, args.plan_sha)
    if args.worker_phase == 'score':
        score(directory, args.plan_sha)
    else:
        import torch

        device = device_setup(torch, train_capacity=args.worker_phase in ('train', 'verify'))
        if args.worker_phase in ('verify', 'train'):
            train_or_verify(torch, device, directory, args.arm, args.plan_sha, verify=args.worker_phase == 'verify')
        else:
            generate(torch, device, directory, args.arm, args.plan_sha, verify=args.worker_phase == 'verify_generate')


if __name__ == '__main__':
    main()
