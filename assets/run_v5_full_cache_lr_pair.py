"""E094: bounded full-cache E4/Adam continuation; no core changes or promotion.

Actual production BeatDataset, forward, loss, accumulation, update, clipping and
RK4 sampler. Only scheduling/logging are local; no broad validation pass during
training, so reserved confirmation candidates remain unread.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import types
import zipfile

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
import local_v5_pilot as p
from utils.training_safety import accumulation_batch_plan, validate_accumulation_checkpoint
from utils.temporal_training import validate_auxiliary_options

OUT = ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/full_cache_lr_pair_v1'
PARENT = ROOT/'checkpoints/beat'/p.PILOT/'model/ckpt_e004.tar'
PARENT_SHA = '7b10c93c4e6adb6b23324ad1a04306748db813e8dd392c724fb8b5842666a139'
CACHE = ROOT/'data/BEAT/beat_cache'/p.CACHE
BRANCHES = {'control': .0002, 'low_lr': .00002}
STARTS = (0, 1000, 2000, 3000, 4000)
TRAIN_SECONDS, EVAL_SECONDS, TOTAL_SECONDS = 1800, 900, 7200
PERM_SEED, TRAIN_SEED, EVAL_SEED = 620925, 720925, 1234


def write(name, value):
    target = OUT/name
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, target)


def digest(path):
    return p.file_hash(Path(path))


def nested_hash(value):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            h.update(b'dict')
            for k in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                visit(k); visit(x[k])
        elif isinstance(x, (tuple, list)):
            h.update(type(x).__name__.encode())
            for v in x: visit(v)
        else:
            h.update(repr((type(x).__name__, x)).encode())
    visit(value)
    return h.hexdigest()


def sources():
    files = [f for sub in ('models', 'trainers', 'datasets', 'utils', 'options')
             for f in sorted((ROOT/sub).rglob('*.py'))]
    files += [Path(__file__), ROOT/'runner.py', ROOT/'assets/local_v5_pilot.py',
              ROOT/'assets/probe_local_v5_gradients.py', ROOT/'assets/train_local_v5_paired_short.py']
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def cache_bindings():
    files = []
    for split in ('train', 'val'):
        base = CACHE/split
        files += [base/'bvh_rot_cache_len34_stride10/motion_manifest.json',
                  base/'aud_feat_cache/hubert_large_ls960_ft/manifest.json',
                  base/'axis_angle_mean.npy', base/'axis_angle_std.npy',
                  base/'facial52/json_mean.npy', base/'facial52/json_std.npy']
    return {f.relative_to(ROOT).as_posix(): digest(f) for f in files}


def prepare():
    assert digest(PARENT) == PARENT_SHA
    checkpoint = torch.load(str(PARENT), map_location='cpu', mmap=True)
    cfg = checkpoint['config']
    p.validate_training_logic_checkpoint(cfg)
    validate_accumulation_checkpoint(cfg, 2)
    assert checkpoint['ep'] == 4 and checkpoint['total_it'] == 1505
    assert sorted({int(v['step']) for v in checkpoint['opt_encoder']['state'].values()}) == [755]
    assert (cfg['batch_size'], cfg['grad_accum_steps'], cfg['lr']) == (128, 2, .0002)
    assert (cfg['fm_prefix_unconditional_prob'], cfg['fm_prefix_context_noise_std']) == (.2, .02)
    assert not any(cfg[k] for k in ('remove_audio', 'remove_style', 'use_single_style',
                                  'addTextCond', 'addEmoCond', 'overlap_len', 'rot_6d'))
    for split, count in (('train', 38468), ('val', 4609)):
        base = CACHE/split
        m = json.loads((base/'bvh_rot_cache_len34_stride10/motion_manifest.json').read_text())
        h = json.loads((base/'aud_feat_cache/hubert_large_ls960_ft/manifest.json').read_text())
        assert m['cache_id'] == h['source_motion_cache_id'] == cfg['motion_cache_ids'][split]
        assert m['sample_count'] == h['sample_count'] == count
        assert p.validate_axis_angle_stats(base) == cfg['axis_angle_stats_id']
    OUT.mkdir(exist_ok=False)
    orders = np.stack([torch.randperm(38468, generator=torch.Generator().manual_seed(PERM_SEED+e)).numpy()
                       for e in range(5, 10)])
    np.save(OUT/'epoch_orders.npy', orders)
    protocol = {
        'experiment': 'E-094 formal full-cache LR transfer', 'status': 'FROZEN_BEFORE_UPDATES',
        'authorization': 'User continued the concrete E093 proposal: restore smoke, paired five epochs, original100 pure-output regression.',
        'parent': str(PARENT), 'parent_sha256': PARENT_SHA,
        'parent_model_sha256': nested_hash(checkpoint['encoder']),
        'parent_adam_sha256': nested_hash(checkpoint['opt_encoder']),
        'parent_adam_state_sha256': nested_hash(checkpoint['opt_encoder']['state']),
        'source_hashes': sources(), 'cache_bindings': cache_bindings(),
        'train_count': 38468, 'start_epoch_zero_based': 4, 'additional_epochs': 5,
        'start_adam_step': 755, 'end_adam_step': 1510,
        'microbatches_per_epoch': 301, 'updates_per_epoch': 151,
        'branches_in_order': BRANCHES, 'microbatch': 128, 'grad_accum_steps': 2,
        'last_microbatch': 68, 'effective_full_batch': 256, 'precision': 'FP32',
        'optimizer': 'Restore complete Adam755, including all moments and counters; change param-group LR only; clip0.5 via unchanged production update.',
        'training': 'Full 38468 windows every epoch; unchanged formal v5 losses and GT prefix mixture (.2 unconditional, .02 context noise). Actual BeatDataset; no validation, model selection or schedule during training.',
        'epoch_orders_sha256': digest(OUT/'epoch_orders.npy'),
        'training_rng': f'Order randperm seed {PERM_SEED}+epoch. Reset Python/NumPy/Torch/CUDA to {TRAIN_SEED}+epoch*1000+microbatch before each production forward, equally for both branches.',
        'smoke': 'One discarded full256 update from identical E4/Adam; compare first actual control and low-LR losses and clipped gradient hashes against smoke. Reload checkpoint file separately for each.',
        'evaluation_indices': [s+i for s in STARTS for i in range(20)],
        'evaluation': 'Recompute E4 and both endpoints on the original100 validation windows, teacher and rolling prefix, RK4/50,20+10+4, zero postprocessing. First window of every chain has no known prefix; subsequent teacher has exact currentGT20, rolling has own previous[10:30].',
        'evaluation_rng': 'New frozen paired schedule: seed1234+window_offset, batch5 independent chains per call. Identical noise for all three models/modes. Not bitwise comparison to archived serial outputs.',
        'evaluation_batch_note': 'Five independent chains batched for runtime; raw production sample_with_inpaint, no chain crosses a batch element. Original100 physical frames and same inference settings; E4 is rerun under this same protocol.',
        'evaluation_support': 'Only predicted frames20:30; stitch200 committed frames per chain, exclude each initial20; report each of five chains, arms/fingers, fidelity, excursion, speed, expression. One seed; descriptive regression, no independent confirmation or significance claim.',
        'decision': 'Report paired change lowLR vs same-budget originalLR and E4; no new quality threshold, intermediate selection, automatic extension or default promotion. Existing tiny-capacity gates do not certify full-data quality.',
        'reserved_confirmation': 'R016/R017/R052 candidate chains are not read. No full validation/internal epoch validation pass.',
        'max_training_seconds_per_branch': TRAIN_SECONDS,
        'max_evaluation_seconds_per_model_both_modes': EVAL_SECONDS,
        'max_total_seconds': TOTAL_SECONDS, 'max_cuda_allocated_mib': 8192,
        'stop': 'Nonfinite/state/source/cache mismatch/OOM/time cap stops; preserve partial receipts, do not retry, shrink batch, reset Adam or increase budget. Save each endpoint before evaluation.',
        'limitations': 'Single historical initialization and new paired random stream; known100 windows from five chains. Does not establish full-validation generalization, convergence, perceptual quality or population OT claims.'}
    write('protocol.json', protocol)
    write('config.json', cfg)
    with zipfile.ZipFile(OUT/'source_snapshot.zip', 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for rel in protocol['source_hashes']: z.write(ROOT/rel, rel)
    write('status.json', {'stage': 'PREPARED'})
    print('E094_PREPARED '+str(OUT), flush=True)


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def make_options(cfg, label, lr):
    opt = types.SimpleNamespace(**copy.deepcopy(cfg))
    opt.name = 'beat_FM_aa_principal_v5_full_lr_'+label+'_v1'
    opt.save_root = str(ROOT/'checkpoints/beat'/opt.name)
    opt.model_dir = str(Path(opt.save_root)/'model')
    opt.meta_dir = str(Path(opt.save_root)/'meta')
    opt.lr = lr
    opt.reset_lr = True
    opt.resume = True
    opt.num_epochs = 10
    opt.device = torch.device('cuda:0')
    opt.ckpt = 'ckpt_e009.tar'
    return opt


def restore(cfg, label, lr, dataset, protocol):
    opt = make_options(cfg, label, lr)
    validate_auxiliary_options(opt)
    p.validate_beat_prefix_options(opt)
    seed(1234)
    opt.mode = 'test'  # Avoid creating a W&B run; all training methods remain unchanged.
    trainer = p.construct(opt)
    opt.mode = 'train'
    state = torch.load(str(PARENT), map_location='cpu', mmap=True)
    trainer.encoder.load_state_dict(state['encoder'], strict=True)
    trainer.opt_encoder = torch.optim.Adam(trainer.encoder.parameters(), lr=cfg['lr'])
    trainer.opt_encoder.load_state_dict(state['opt_encoder'])
    model_hash = nested_hash(trainer.encoder.state_dict())
    adam_hash = nested_hash(trainer.opt_encoder.state_dict())
    assert model_hash == protocol['parent_model_sha256']
    assert adam_hash == protocol['parent_adam_sha256']
    for group in trainer.opt_encoder.param_groups: group['lr'] = lr
    assert nested_hash(trainer.opt_encoder.state_dict()['state']) == protocol['parent_adam_state_sha256']
    normalized = trainer.opt_encoder.state_dict()
    normalized['param_groups'] = copy.deepcopy(normalized['param_groups'])
    for group, old in zip(normalized['param_groups'], state['opt_encoder']['param_groups']):
        group['lr'] = old['lr']
    assert nested_hash(normalized) == protocol['parent_adam_sha256']
    del state, normalized
    trainer.axis_angle_mean = torch.as_tensor(dataset.mean_pose_axis_angle, device=opt.device, dtype=torch.float32)
    trainer.axis_angle_std = torch.as_tensor(np.maximum(dataset.std_pose_axis_angle, .01), device=opt.device, dtype=torch.float32)
    trainer.train_mode()
    trainer.zero_grad([trainer.opt_encoder])
    write(label+'/restore.json', {'model_sha256': model_hash, 'adam_sha256_before_lr': adam_hash,
        'adam_state_unchanged': True, 'actual_lr': [g['lr'] for g in trainer.opt_encoder.param_groups],
        'adam_steps': sorted({int(v['step']) for v in trainer.opt_encoder.state.values()})})
    return trainer


def feed(trainer, batch):
    motion = torch.cat((batch['pose_axis_angle'], batch['facial']), dim=-1)
    trainer.in_sem = batch['sem'].to(trainer.device)
    cond = {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(trainer.device)}
    trainer.forward([batch['aud_feat'], motion, trainer.one_hot(batch['id'], trainer.opt.speaker_dim)],
                    add_cond=cond, inpaint_dict={})


def finite_state(trainer):
    for v in trainer.encoder.state_dict().values():
        assert torch.isfinite(v).all()
    for st in trainer.opt_encoder.state.values():
        for v in st.values():
            if torch.is_tensor(v): assert torch.isfinite(v).all()


def run():
    started = time.perf_counter()
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    cfg = json.loads((OUT/'config.json').read_text(encoding='utf-8'))
    assert sources() == protocol['source_hashes']
    assert cache_bindings() == protocol['cache_bindings']
    assert digest(PARENT) == protocol['parent_sha256']
    assert digest(OUT/'epoch_orders.npy') == protocol['epoch_orders_sha256']
    with (OUT/'run_started.json').open('x') as f:
        json.dump({'pid': os.getpid(), 'local_time': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
    def status(stage, **extra):
        value = {'stage': stage, 'elapsed_seconds': time.perf_counter()-started, **extra}
        write('status.json', value); print(json.dumps(value), flush=True)
    def check(stage_started=None, cap=None):
        if time.perf_counter()-started > TOTAL_SECONDS: raise TimeoutError('Total budget')
        if stage_started is not None and time.perf_counter()-stage_started > cap: raise TimeoutError('Stage budget')
        if torch.cuda.max_memory_allocated()/2**20 > 8192: raise RuntimeError('CUDA allocated cap')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    orders = np.load(OUT/'epoch_orders.npy')
    for order in orders: assert np.array_equal(np.sort(order), np.arange(38468))
    try:
        status('TRAIN_CACHE_PREFLIGHT')
        opt = make_options(cfg, 'preflight', cfg['lr'])
        train = p.BeatDataset(opt, 'train', build_cache=False)
        assert len(train) == 38468
        p.validate_beat_training_data(train, opt, sample_count=16)
        mutable_order = orders[0].tolist()
        loader = DataLoader(train, batch_size=128, sampler=mutable_order, num_workers=2,
                            pin_memory=True, persistent_workers=True, prefetch_factor=2)
        iterator = iter(loader)
        smoke_batches = [next(iterator), next(iterator)]
        for batch in smoke_batches:
            assert batch['pose_axis_angle'].shape == (128, 34, 141)
            assert batch['pretrain_aud_feat'].shape == (128, 34, 1024)
            assert all(torch.isfinite(batch[k]).all() for k in ('pose_axis_angle', 'facial', 'aud_feat', 'pretrain_aud_feat'))
        del iterator
        write('preflight.json', {'status': 'PASS', 'train_count': len(train), 'workers': 2,
            'batch': 128, 'accumulation': 2, 'order_permutations_complete': True,
            'read_validation_candidates': False, 'cuda_free_mib': torch.cuda.mem_get_info()[0]/2**20})
        status('RESTORE_SMOKE')
        trainer = restore(cfg, 'smoke', cfg['lr'], train, protocol)
        first_grad = {}
        def capture_first(t, target):
            original = t.opt_encoder.step
            def wrapped(*args, **kwargs):
                if not target:
                    target['clipped_gradient_sha256'] = nested_hash({n: v.grad for n, v in t.encoder.named_parameters()})
                return original(*args, **kwargs)
            t.opt_encoder.step = wrapped
        capture_first(trainer, first_grad)
        smoke_logs = []
        trainer.epoch = 5
        for i, batch in enumerate(smoke_batches):
            seed(TRAIN_SEED+5000+i); feed(trainer, batch)
            div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
            smoke_logs.append(trainer.update(loss_divisor=div, step_optimizer=step))
            check()
        finite_state(trainer)
        assert sorted({int(v['step']) for v in trainer.opt_encoder.state.values()}) == [756]
        smoke = {'status': 'PASS_DISCARDED', 'losses': smoke_logs, **first_grad,
                 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20, 'steps_after': 756}
        write('smoke.json', smoke)
        del trainer, smoke_batches
        gc.collect(); torch.cuda.empty_cache()
        endpoints = {}
        for label, lr in BRANCHES.items():
            status('RESTORING_BRANCH', branch=label)
            trainer = restore(cfg, label, lr, train, protocol)
            save_root = Path(trainer.opt.save_root)
            if save_root.exists(): raise FileExistsError(str(save_root))
            Path(trainer.opt.model_dir).mkdir(parents=True)
            Path(trainer.opt.meta_dir).mkdir()
            actual_cfg = {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(trainer.opt).items()}
            (save_root/'local_config.json').write_text(json.dumps(actual_cfg, indent=2))
            first_grad = {}; capture_first(trainer, first_grad)
            training_started = time.perf_counter()
            updates = 0
            epoch_reports = []
            with (OUT/label/'training.jsonl').open('x', encoding='utf-8') as log:
                for epoch in range(5, 10):
                    trainer.epoch = epoch; trainer.train_mode()
                    trainer.zero_grad([trainer.opt_encoder])
                    mutable_order[:] = orders[epoch-5].tolist()
                    total_loss = 0.
                    for i, batch in enumerate(loader):
                        check(training_started, TRAIN_SECONDS)
                        seed(TRAIN_SEED+epoch*1000+i); feed(trainer, batch)
                        div, step = accumulation_batch_plan(i, 38468, 128, 2, len(batch['id']))
                        losses = trainer.update(loss_divisor=div, step_optimizer=step)
                        updates += int(step)
                        row = {'epoch': epoch, 'microbatch': i, 'batch_count': len(batch['id']),
                               'loss_divisor': div, 'optimizer_step': step, 'adam_step': 755+updates,
                               'rng_seed': TRAIN_SEED+epoch*1000+i, 'losses': losses}
                        log.write(json.dumps(row)+'\n')
                        total_loss += float(trainer.final_loss.detach())*len(batch['id'])
                        if epoch == 5 and i < 2: assert losses == smoke_logs[i], (label, i, 'first losses differ')
                        if epoch == 5 and i == 1:
                            assert first_grad == {'clipped_gradient_sha256': smoke['clipped_gradient_sha256']}
                            write(label+'/first_update.json', {'status': 'PASS', **first_grad, 'actual_lr': lr})
                        if i % 25 == 0:
                            log.flush()
                            status('TRAINING', branch=label, epoch=epoch, microbatch=i,
                                   updates=updates, training_seconds=time.perf_counter()-training_started,
                                   loss=float(trainer.final_loss.detach()))
                    assert i == 300 and len(batch['id']) == 68 and div == 1 and step
                    assert updates == (epoch-4)*151
                    epoch_reports.append({'epoch': epoch, 'samples': 38468,
                        'weighted_mean_loss': total_loss/38468, 'updates': updates})
                    finite_state(trainer); check(training_started, TRAIN_SECONDS)
                    write(label+'/epochs.json', epoch_reports)
            train_elapsed = time.perf_counter()-training_started
            assert updates == 755
            steps = sorted({int(v['step']) for v in trainer.opt_encoder.state.values()})
            assert steps == [1510]
            status('SAVING_ENDPOINT', branch=label)
            checkpoint = Path(trainer.opt.model_dir)/'ckpt_e009.tar'
            model_hash = nested_hash(trainer.encoder.state_dict())
            adam_hash = nested_hash(trainer.opt_encoder.state_dict())
            trainer.save(str(checkpoint), 9, 3010, None, None, None, 99999, 99999, 0)
            saved = torch.load(str(checkpoint), map_location='cpu', mmap=True)
            assert nested_hash(saved['encoder']) == model_hash
            assert nested_hash(saved['opt_encoder']) == adam_hash
            del saved
            endpoints[label] = {'path': str(checkpoint), 'sha256': digest(checkpoint),
                'model_sha256': model_hash, 'adam_sha256': adam_hash, 'adam_steps': steps,
                'additional_updates': updates, 'training_seconds': train_elapsed,
                'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20}
            write(label+'/endpoint.json', endpoints[label])
            del trainer
            gc.collect(); torch.cuda.empty_cache()
        del loader, train
        gc.collect(); torch.cuda.empty_cache()
        status('PREPARING_KNOWN100_ONLY')
        eval_opt = make_options(cfg, 'evaluation', cfg['lr'])
        validation = p.BeatDataset(eval_opt, 'val', build_cache=False)
        assert len(validation) == 4609
        # Never iterate the full validation dataset: materialize only original100.
        batches = [torch.utils.data.default_collate([validation[s+i] for s in STARTS]) for i in range(20)]
        target = np.stack([torch.cat((b['pose_axis_angle'], b['facial']), -1).numpy() for b in batches], axis=1)
        from utils.window_stitching import audio_windows_are_consecutive
        for i in range(1, 20):
            for ci in range(5):
                assert torch.allclose(batches[i-1]['pose_axis_angle'][ci, 10:], batches[i]['pose_axis_angle'][ci, :24], atol=1e-5, rtol=0)
                assert audio_windows_are_consecutive(batches[i-1]['audio'][ci], batches[i]['audio'][ci], pose_stride=10, pose_fps=15, audio_fps=16000)
        np.savez_compressed(OUT/'evaluation_data.npz', target=target,
            audio=np.stack([x['audio'].numpy() for x in batches], axis=1),
            aa_mean=validation.mean_pose_axis_angle, aa_std=np.maximum(validation.std_pose_axis_angle, .01),
            face_mean=np.load(CACHE/'train/facial52/json_mean.npy'), face_std=np.load(CACHE/'train/facial52/json_std.npy'))
        del validation
        eval_reports = {}
        for label, checkpoint in [('e4', PARENT)]+[(k, Path(v['path'])) for k, v in endpoints.items()]:
            status('RESTORING_EVALUATION', branch=label)
            eo = make_options(cfg, label, BRANCHES.get(label, cfg['lr']))
            eo.mode = 'test'
            trainer = p.construct(eo)
            saved = torch.load(str(checkpoint), map_location='cpu', mmap=True)
            trainer.encoder.load_state_dict(saved['encoder'], strict=True)
            assert nested_hash(trainer.encoder.state_dict()) == (protocol['parent_model_sha256'] if label == 'e4' else endpoints[label]['model_sha256'])
            del saved
            trainer.eval_mode()
            evaluation_started = time.perf_counter()
            modes = {}
            with torch.no_grad():
                for mode in ('teacher', 'rolling'):
                    rows = []; previous = None
                    for i, batch in enumerate(batches):
                        check(evaluation_started, EVAL_SECONDS)
                        seed(EVAL_SEED+i)
                        gt = torch.cat((batch['pose_axis_angle'], batch['facial']), -1).to(eo.device)
                        context = torch.zeros_like(gt); mask = torch.zeros_like(gt, dtype=torch.bool)
                        if i:
                            context[:, :20] = gt[:, :20] if mode == 'teacher' else previous[:, 10:30]
                            mask[:, :20] = True
                        condition = {'gt': context, 'outpainting_mask': mask}
                        # Same production sampler and kwargs as generate_batch; progress only disabled.
                        pred = trainer.diffusion.sample_with_inpaint(trainer.encoder, (5, 34, 192),
                            model_kwargs={'audio_emb': batch['aud_feat'].to(eo.device),
                                'length': torch.full((5,), 34, dtype=torch.long, device=eo.device),
                                'person_id': trainer.one_hot(batch['id'], eo.speaker_dim).to(eo.device),
                                'add_cond': {'pretrain_aud_feat': batch['pretrain_aud_feat'].to(eo.device)},
                                'y': condition, 'pe_type': eo.PE},
                            inpaint_dict=condition, progress=False, device=eo.device)
                        assert pred.shape == (5, 34, 192) and torch.isfinite(pred).all()
                        if i: assert torch.equal(pred[:, :20], context[:, :20])
                        rows.append(pred.cpu().numpy()); previous = pred
                        status('EVALUATING', branch=label, mode=mode, offset=i,
                               evaluation_seconds=time.perf_counter()-evaluation_started)
                    modes[mode] = np.stack(rows, axis=1)
                    np.save(OUT/(label+'_'+mode+'.npy'), modes[mode])
                assert np.array_equal(modes['teacher'][:, 0], modes['rolling'][:, 0])
            check(evaluation_started, EVAL_SECONDS)
            eval_reports[label] = {'seconds': time.perf_counter()-evaluation_started,
                'first_window_teacher_rolling_exact': True,
                'outputs': {m: digest(OUT/(label+'_'+m+'.npy')) for m in modes}}
            write(label+'/evaluation.json', eval_reports[label])
            del trainer, previous, pred
            gc.collect(); torch.cuda.empty_cache()
        assert sources() == protocol['source_hashes'] and cache_bindings() == protocol['cache_bindings']
        check()
        write('report.json', {'status': 'COMPLETE_PENDING_OFFLINE_METRICS', 'endpoints': endpoints,
            'evaluation': eval_reports, 'elapsed_seconds': time.perf_counter()-started,
            'source_unchanged': True, 'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
            'evaluation_data_sha256': digest(OUT/'evaluation_data.npz')})
        status('COMPLETE_PENDING_OFFLINE_METRICS')
    except Exception as error:
        status('STOPPED', error=repr(error))
        write('failure.json', {'error': repr(error), 'elapsed_seconds': time.perf_counter()-started})
        raise


if __name__ == '__main__':
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('prepare', 'run'))
    args = ap.parse_args()
    (prepare if args.action == 'prepare' else run)()
