"""Train Directed Holistic Latent Flow Matching and run 180-frame rolling benchmark.

Strictly trains on BEAT train split (38,468 windows) and evaluates rolling
180-frame self-generated rollouts on the exact 4 open validation recordings
(Scott 93, Scott 92, Lawrence 94, Lawrence 90) x 2 seeds (144123, 244123)
from official_e9_rolling_val_v2_run01/conditions.npz.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lmdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from models.temporal_motion_vae import HolisticTemporalVAE, compute_so3_kinematics
from tools.eval_holistic_benchmark import (
    ARM_IDX,
    TORSO_IDX,
    evaluate_predictions,
    evaluate_saved_baselines,
    format_report_summary,
    load_benchmark_reference,
)
from utils.beat_fk import BeatUpperBodyFK, ELBOW_CANON_IDX, FINGERTIP_CANON_IDX, WRIST_CANON_IDX

CACHE_ROOT = Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4")


def _load_and_resize_hubert_chunk(args_tuple):
    hub_dir, start_idx, end_idx = args_tuple
    out = np.empty((end_idx - start_idx, 34, 1024), dtype=np.float16)
    for offset, idx in enumerate(range(start_idx, end_idx)):
        arr = np.load(os.path.join(hub_dir, f"{idx:05d}.npy"))  # [L, 1024]
        L = arr.shape[0]
        if L == 34:
            out[offset] = arr.astype(np.float16)
        else:
            # Exact match to F.interpolate(mode='linear', align_corners=True)
            pos = np.linspace(0.0, L - 1, 34, dtype=np.float32)
            i0 = np.floor(pos).astype(np.int64)
            i1 = np.minimum(i0 + 1, L - 1)
            w = (pos - i0)[:, None]
            interp = arr[i0] * (1.0 - w) + arr[i1] * w
            out[offset] = interp.astype(np.float16)
    return start_idx, end_idx, out


def load_vae(vae_ckpt_path: Path, device: torch.device) -> Tuple[HolisticTemporalVAE, dict]:
    ckpt = torch.load(vae_ckpt_path, map_location=device)
    vargs = ckpt["args"]
    vae = HolisticTemporalVAE(
        num_joints=47,
        expression_dim=51,
        ges_latent_dim=int(vargs.get("ges_latent_dim", 64)),
        exp_latent_dim=int(vargs.get("exp_latent_dim", 32)),
        ges_hidden_dim=int(vargs.get("ges_hidden_dim", 256)),
        exp_hidden_dim=int(vargs.get("exp_hidden_dim", 160)),
        ges_downsample=int(vargs.get("ges_downsample", 4)),
        exp_downsample=2,
    ).to(device)
    vae.load_state_dict(ckpt["ema_model"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


@torch.no_grad()
def prepare_training_tensors(
    vae: HolisticTemporalVAE,
    vae_ckpt: dict,
    device: torch.device,
    cache_root: Path = CACHE_ROOT,
):
    """Preload LMDB motions, Mel, Speaker ID, HuBERT, and pre-encode VAE latents."""
    t0 = time.time()
    train_dir = cache_root / "train"
    aa_mean = vae_ckpt["aa_mean"].astype(np.float32)
    aa_std = np.maximum(vae_ckpt["aa_std"].astype(np.float32), 1e-2)

    lmdb_path = str(train_dir / "bvh_rot_cache_len34_stride10")
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=True)
    with env.begin(write=False) as txn:
        n = txn.stat()["entries"]
        aa_all = np.empty((n, 34, 141), dtype=np.float32)
        face_all = np.empty((n, 34, 51), dtype=np.float32)
        mel_all = np.empty((n, 34, 128), dtype=np.float16)
        spk_all = np.empty((n,), dtype=np.int16)
        for idx, (_, val) in enumerate(txn.cursor()):
            obj = pickle.loads(val)
            aa_all[idx] = obj[1].astype(np.float32) * aa_std + aa_mean
            face_all[idx] = obj[4].astype(np.float32)
            mel_all[idx] = obj[3].astype(np.float16)
            spk_all[idx] = int(np.asarray(obj[8]).reshape(-1)[0])
    env.close()
    print(f"[Data] LMDB loaded ({n} windows) in {time.time() - t0:.1f}s")

    # Encode full 34-frame latents AND causal 20-frame prefix latents with frozen EMA VAE
    t1 = time.time()
    bs = 512
    ges_ds = int(vae.ges_downsample)
    t_ges = 17 if ges_ds == 2 else 9
    t_ges_pref = 10 if ges_ds == 2 else 5
    z_ges_all = np.empty((n, t_ges, vae.ges_latent_dim), dtype=np.float32)
    z_exp_all = np.empty((n, 17, vae.exp_latent_dim), dtype=np.float32)
    z_ges_pref = np.empty((n, t_ges_pref, vae.ges_latent_dim), dtype=np.float32)
    z_exp_pref = np.empty((n, 10, vae.exp_latent_dim), dtype=np.float32)

    for s in range(0, n, bs):
        e = min(s + bs, n)
        aa_b = torch.from_numpy(aa_all[s:e]).to(device)
        face_b = torch.from_numpy(face_all[s:e]).to(device)
        rot6d_b = vae.axis_angle_to_6d_flat(aa_b)

        g_mu, _, _ = vae.encode_gesture(rot6d_b)
        e_mu, _, _ = vae.encode_expression(face_b)
        z_ges_all[s:e] = g_mu.cpu().numpy()
        z_exp_all[s:e] = e_mu.cpu().numpy()

        # Causal 20-frame prefix encoding (zero future leakage, exact match to rolling inference!)
        gp_mu, _, _ = vae.encode_gesture(rot6d_b[:, :20])
        ep_mu, _, _ = vae.encode_expression(face_b[:, :20])
        z_ges_pref[s:e] = gp_mu.cpu().numpy()
        z_exp_pref[s:e] = ep_mu.cpu().numpy()

    del aa_all, face_all
    print(f"[Data] VAE pre-encoded full & 20-frame causal prefixes in {time.time() - t1:.1f}s")

    # Standardize latents using full-window training mean/std
    ges_lat_mean = z_ges_all.mean(axis=(0, 1), keepdims=False).astype(np.float32)
    ges_lat_std = np.maximum(z_ges_all.std(axis=(0, 1), keepdims=False), 1e-4).astype(np.float32)
    exp_lat_mean = z_exp_all.mean(axis=(0, 1), keepdims=False).astype(np.float32)
    exp_lat_std = np.maximum(z_exp_all.std(axis=(0, 1), keepdims=False), 1e-4).astype(np.float32)

    z_ges_all = ((z_ges_all - ges_lat_mean) / ges_lat_std).astype(np.float32)
    z_ges_pref = ((z_ges_pref - ges_lat_mean) / ges_lat_std).astype(np.float32)
    z_exp_all = ((z_exp_all - exp_lat_mean) / exp_lat_std).astype(np.float32)
    z_exp_pref = ((z_exp_pref - exp_lat_mean) / exp_lat_std).astype(np.float32)

    # Parallel load & resize HuBERT features into float16 RAM array (~2.68 GB)
    t2 = time.time()
    hub_dir = str(train_dir / "aud_feat_cache" / "hubert_large_ls960_ft")
    hub_all = np.empty((n, 34, 1024), dtype=np.float16)
    chunk_size = 1024
    tasks = [(hub_dir, s, min(s + chunk_size, n)) for s in range(0, n, chunk_size)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for s, e, arr in ex.map(_load_and_resize_hubert_chunk, tasks):
            hub_all[s:e] = arr
    print(f"[Data] HuBERT loaded & resized ({hub_all.nbytes / 1e9:.2f} GB fp16) in {time.time() - t2:.1f}s")

    stats = {
        "ges_lat_mean": ges_lat_mean,
        "ges_lat_std": ges_lat_std,
        "exp_lat_mean": exp_lat_mean,
        "exp_lat_std": exp_lat_std,
    }
    return z_ges_all, z_ges_pref, z_exp_all, z_exp_pref, mel_all, hub_all, spk_all, stats


@torch.no_grad()
def run_rolling_benchmark(
    model: DirectedLatentFlowModel,
    matcher: LatentFlowMatcher,
    vae: HolisticTemporalVAE,
    lat_stats: dict,
    ref: dict,
    device: torch.device,
    seeds=(144123, 244123),
    steps: int = 25,
    cfg_scale: float = 1.0,
    lookahead_blend_frames: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict, float]:
    """Run exact 16-window rolling 180-frame self-history rollout.

    When lookahead_blend_frames=0: pure zero-postprocessing hard commit.
    When lookahead_blend_frames>0 (up to 4): strictly causal overlap cross-fade
    between the previous window's already-generated lookahead frames [30:34]
    and the current window's first generated frames [20:24] on SO(3)/blendshapes.
    """
    model.eval()
    vae.eval()

    ges_mean = torch.from_numpy(lat_stats["ges_lat_mean"]).to(device)
    ges_std = torch.from_numpy(lat_stats["ges_lat_std"]).to(device)
    exp_mean = torch.from_numpy(lat_stats["exp_lat_mean"]).to(device)
    exp_std = torch.from_numpy(lat_stats["exp_lat_std"]).to(device)
    face_mean = torch.from_numpy(ref["face_mean"]).to(device)
    face_std = torch.from_numpy(ref["face_std"]).to(device)

    mel_all = torch.from_numpy(ref["mel"]).to(device)          # [4, 16, 34, 128]
    hub_all = torch.from_numpy(ref["hubert"]).to(device)       # [4, 16, 34, 1024]
    spk_all = torch.from_numpy(ref["speaker"]).to(device)      # [4]

    n_seeds = len(seeds)
    pred_aa = np.zeros((n_seeds, 4, 180, 141), dtype=np.float32)
    pred_face = np.zeros((n_seeds, 4, 180, 51), dtype=np.float32)
    blend_n = max(0, min(4, int(lookahead_blend_frames)))
    ges_ds = int(vae.ges_downsample)
    t_ges = 17 if ges_ds == 2 else 9
    t_ges_pref = 10 if ges_ds == 2 else 5
    ges_pad = (0, 0) if ges_ds == 2 else (1, 1)

    t0 = time.time()
    for s_idx, seed in enumerate(seeds):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

        # Running self-generated history in model's native spaces (6D gesture, norm facial)
        committed_6d = torch.zeros(4, 180, 47 * 6, device=device)
        committed_exp_norm = torch.zeros(4, 180, 51, device=device)
        prev_lookahead_6d = None
        prev_lookahead_exp = None

        for k in range(16):
            mel_k = mel_all[:, k]
            hub_k = hub_all[:, k]

            if k == 0:
                prefix_ges = None
                mask_ges = None
                prefix_exp = None
                mask_exp = None
            else:
                # Self-generated last 20 committed frames: [10*k : 10*k + 20]
                h_start = 10 * k
                h_end = h_start + 20
                hist_6d = committed_6d[:, h_start:h_end]            # [4, 20, 282]
                hist_exp = committed_exp_norm[:, h_start:h_end]     # [4, 20, 51]

                gp_mu, _, _ = vae.encode_gesture(hist_6d)           # [4, t_ges_pref, Dg]
                ep_mu, _, _ = vae.encode_expression(hist_exp)       # [4, 10, De]
                gp_norm = (gp_mu - ges_mean) / ges_std
                ep_norm = (ep_mu - exp_mean) / exp_std

                prefix_ges = torch.zeros(4, t_ges, vae.ges_latent_dim, device=device)
                prefix_ges[:, :t_ges_pref] = gp_norm
                mask_ges = torch.zeros(4, t_ges, 1, device=device)
                mask_ges[:, :t_ges_pref] = 1.0

                prefix_exp = torch.zeros(4, 17, vae.exp_latent_dim, device=device)
                prefix_exp[:, :10] = ep_norm
                mask_exp = torch.zeros(4, 17, 1, device=device)
                mask_exp[:, :10] = 1.0

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=torch.bfloat16):
                zg, ze = matcher.sample(
                    model,
                    ges_shape=(4, t_ges, vae.ges_latent_dim),
                    exp_shape=(4, 17, vae.exp_latent_dim),
                    mel=mel_k,
                    hubert=hub_k,
                    speaker_id=spk_all,
                    prefix_ges=prefix_ges,
                    mask_ges=mask_ges,
                    prefix_exp=prefix_exp,
                    mask_exp=mask_exp,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    generator=gen,
                )
            zg, ze = zg.float(), ze.float()

            # Unstandardize latents & decode 34 frames
            zg_raw = zg * ges_std + ges_mean
            ze_raw = ze * exp_std + exp_mean
            dec_6d = vae.decode_gesture(zg_raw, target_len=34, pad=ges_pad)
            dec_exp_norm = vae.decode_expression(ze_raw, target_len=34, pad=(0, 0))

            if k == 0:
                committed_6d[:, :30] = dec_6d[:, :30]
                committed_exp_norm[:, :30] = dec_exp_norm[:, :30]
            else:
                c0 = 10 * k + 20
                new_6d = dec_6d[:, 20:30].clone()
                new_exp = dec_exp_norm[:, 20:30].clone()
                if blend_n > 0 and prev_lookahead_6d is not None:
                    # Strictly causal cosine cross-fade over already-generated lookahead [0:blend_n]
                    t_phase = torch.linspace(1.0, blend_n, blend_n, device=device) / float(blend_n + 1)
                    w_new = (0.5 - 0.5 * torch.cos(math.pi * t_phase)).view(1, blend_n, 1)
                    # Blend in 6D -> Gram-Schmidt re-orthonormalizes onto SO(3) cleanly
                    new_6d[:, :blend_n] = (1.0 - w_new) * prev_lookahead_6d[:, :blend_n] + w_new * new_6d[:, :blend_n]
                    new_exp[:, :blend_n] = (1.0 - w_new) * prev_lookahead_exp[:, :blend_n] + w_new * new_exp[:, :blend_n]
                committed_6d[:, c0 : c0 + 10] = new_6d
                committed_exp_norm[:, c0 : c0 + 10] = new_exp

            prev_lookahead_6d = dec_6d[:, 30:34].clone()
            prev_lookahead_exp = dec_exp_norm[:, 30:34].clone()

        pred_aa[s_idx] = vae.flat_6d_to_axis_angle(committed_6d).cpu().numpy()
        pred_face[s_idx] = (committed_exp_norm * face_std + face_mean).cpu().numpy()

    elapsed = time.time() - t0
    report = evaluate_predictions(pred_aa, pred_face, ref["gt_aa"], ref["gt_face"])
    return pred_aa, pred_face, report, elapsed


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae_ckpt", type=str, default="checkpoints/beat/beat_temporal_vae_v1/vae_best.pt")
    parser.add_argument("--save_dir", type=str, default="checkpoints/beat/beat_latent_fm_v1")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--audio_specaug_prob", type=float, default=0.0)
    parser.add_argument("--audio_drop_prob", type=float, default=0.10)
    parser.add_argument("--decoded_loss_weight", type=float, default=0.0)
    parser.add_argument("--pred_type", type=str, default="x0", choices=["x0", "v"])
    parser.add_argument("--attn_type", type=str, default="rope_conformer", choices=["rope_conformer", "linear"])
    parser.add_argument("--no_expr_to_ges", action="store_true")
    parser.add_argument("--no_prefix_drift", action="store_true")
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--per_token_cond", action="store_true")
    parser.add_argument("--ges_adaln_smooth", action="store_true")
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--sample_steps", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    vae, vae_ckpt = load_vae(Path(args.vae_ckpt), device)
    z_ges_all, z_ges_pref, z_exp_all, z_exp_pref, mel_all, hub_all, spk_all, lat_stats = (
        prepare_training_tensors(vae, vae_ckpt, device)
    )
    ref = load_benchmark_reference()

    # Keep entire pre-encoded dataset on GPU (~3.3 GB total) for zero CPU/PCIe bottleneck!
    n_samples = z_ges_all.shape[0]
    t_gpu = time.time()
    z_ges_t = torch.from_numpy(z_ges_all).to(device)
    z_ges_pref_t = torch.from_numpy(z_ges_pref).to(device)
    z_exp_t = torch.from_numpy(z_exp_all).to(device)
    z_exp_pref_t = torch.from_numpy(z_exp_pref).to(device)
    mel_t = torch.from_numpy(mel_all).to(device)      # fp16
    hub_t = torch.from_numpy(hub_all).to(device)      # fp16 (~2.68 GB)
    spk_t = torch.from_numpy(spk_all).to(device)
    del z_ges_all, z_ges_pref, z_exp_all, z_exp_pref, mel_all, hub_all, spk_all
    steps_per_epoch = n_samples // args.batch_size
    print(f"[Data] Moved full training tensors to {device} in {time.time() - t_gpu:.1f}s "
          f"(allocated={torch.cuda.memory_allocated(device)/1e9:.2f} GB)")

    ges_ds = int(vae.ges_downsample)
    t_ges_pref = 10 if ges_ds == 2 else 5
    ges_pad = (0, 0) if ges_ds == 2 else (1, 1)

    model = DirectedLatentFlowModel(
        ges_latent_dim=vae.ges_latent_dim,
        exp_latent_dim=vae.exp_latent_dim,
        num_speakers=30,
        exp_dim=256,
        exp_layers=6,
        exp_heads=4,
        ges_dim=384,
        ges_layers=8,
        ges_heads=6,
        dropout=args.dropout,
        attn_type=args.attn_type,
        use_expr_to_ges=not args.no_expr_to_ges,
        pred_type=args.pred_type,
        ges_downsample=ges_ds,
        per_token_cond=args.per_token_cond,
        ges_adaln_smooth=args.ges_adaln_smooth,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    matcher = LatentFlowMatcher(pred_type=args.pred_type)

    # Optional low-t decoded SO(3) + FK supervision using frozen VAE decoder
    ges_mean_t = torch.from_numpy(lat_stats["ges_lat_mean"]).to(device)
    ges_std_t = torch.from_numpy(lat_stats["ges_lat_std"]).to(device)
    fk_module = BeatUpperBodyFK().to(device) if args.decoded_loss_weight > 0 else None
    joint_w = torch.ones(47, device=device)
    joint_w[ARM_IDX] = 3.0
    joint_w[TORSO_IDX] = 1.5
    joint_w = joint_w / joint_w.mean()
    fk_w = torch.ones(47, device=device)
    fk_w[ELBOW_CANON_IDX + WRIST_CANON_IDX] = 3.0
    fk_w[FINGERTIP_CANON_IDX] = 2.0
    fk_w = fk_w / fk_w.mean()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] DirectedLatentFlowModel: {n_params / 1e6:.2f}M params "
          f"(pred={args.pred_type}, attn={args.attn_type}, expr2ges={not args.no_expr_to_ges}, "
          f"drift={not args.no_prefix_drift}, ema={not args.no_ema}, per_tok={args.per_token_cond}, dec_w={args.decoded_loss_weight})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(1000, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(not use_bf16 and torch.cuda.is_available()))
    print(f"[Train] epochs={args.epochs} steps/ep={steps_per_epoch} total_steps={total_steps} amp={amp_dtype}")

    global_step = 0
    best_score = 999999.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_g = 0.0
        ep_e = 0.0
        n_b = 0

        perm = torch.randperm(n_samples, device=device)
        for step_idx in range(steps_per_epoch):
            idx = perm[step_idx * args.batch_size : (step_idx + 1) * args.batch_size]
            zg = z_ges_t[idx]
            zgp = z_ges_pref_t[idx]
            ze = z_exp_t[idx]
            zep = z_exp_pref_t[idx]
            mel = mel_t[idx].float()
            hub = hub_t[idx].float()
            spk = spk_t[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available(), dtype=amp_dtype):
                losses = matcher.training_loss(
                    model, zg, ze, mel, hub, spk,
                    z_ges_pref=zgp, z_exp_pref=zep,
                    prefix_ges_tokens=t_ges_pref,
                    prefix_exp_tokens=10,
                    audio_drop_prob=args.audio_drop_prob,
                    use_prefix_drift=not args.no_prefix_drift,
                    audio_specaug_prob=args.audio_specaug_prob,
                )
                loss = losses["loss"]

            # Low-t physical decoded SO(3) + FK supervision (runs in fp32 on subset t < 0.45)
            if args.decoded_loss_weight > 0:
                low_idx = torch.where(losses["flow_time"] < 0.45)[0]
                if low_idx.numel() > 0:
                    # Cap subset size to 64 for fast backprop through frozen VAE decoder
                    sub = low_idx[:64]
                    p_z = losses["pred_ges_0"][sub].float() * ges_std_t + ges_mean_t
                    g_z = zg[sub].float() * ges_std_t + ges_mean_t
                    p_6d = vae.decode_gesture(p_z, target_len=34, pad=ges_pad)
                    with torch.no_grad():
                        g_6d = vae.decode_gesture(g_z, target_len=34, pad=ges_pad)
                        g_mats = vae.flat_6d_to_matrix(g_6d)
                        g_vel, _, _ = compute_so3_kinematics(g_mats)
                        g_pos = fk_module(g_mats) * 0.01
                    p_mats = vae.flat_6d_to_matrix(p_6d)
                    p_vel, _, _ = compute_so3_kinematics(p_mats)
                    p_pos = fk_module(p_mats) * 0.01
                    # Supervise all free frames: [0:34] for cold-start rows, [20:34] for warm-prefix rows
                    is_warm = (losses["mask_ges"][sub, 0, 0] > 0.5).view(-1, 1)  # [S, 1]
                    t_idx = torch.arange(34, device=device).view(1, 34)
                    free_f = (~is_warm) | (t_idx >= 20)                          # [S, 34]
                    free_v = free_f[:, 1:]                                       # [S, 33]
                    fm = free_f.to(p_mats.dtype)
                    vm = free_v.to(p_mats.dtype)
                    dec_geo = (((p_mats - g_mats).square().sum(dim=(-2, -1)) * joint_w).mean(dim=-1) * fm).sum() / fm.sum().clamp_min(1.0)
                    dec_vel = (((p_vel - g_vel).square().sum(dim=-1) * joint_w).mean(dim=-1) * vm).sum() / vm.sum().clamp_min(1.0)
                    dec_fk = (((p_pos - g_pos).square().sum(dim=-1) * fk_w).mean(dim=-1) * fm).sum() / fm.sum().clamp_min(1.0)
                    loss = loss + args.decoded_loss_weight * (2.0 * dec_geo + 5.0 * dec_vel + 10.0 * dec_fk)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            global_step += 1
            if args.no_ema:
                ema_model.load_state_dict(model.state_dict())
            else:
                ema_decay = min(float(args.ema_decay), (1 + global_step) / (10 + global_step))
                update_ema(ema_model, model, ema_decay)

            ep_loss += float(loss.item())
            ep_g += float(losses["ges_x0"].item())
            ep_e += float(losses["exp_x0"].item())
            n_b += 1

        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            eval_net = model if args.no_ema else ema_model
            pred_aa, pred_face, rep, eval_s = run_rolling_benchmark(
                eval_net, matcher, vae, lat_stats, ref, device,
                seeds=(144123, 244123), steps=args.sample_steps, cfg_scale=1.0,
                lookahead_blend_frames=4,
            )
            rf = rep["full"]
            r1 = rep["first30"]
            rl = rep["later150"]
            arm_rms = rf["pose_rms_deg"]["arm"]
            arm_j_all = rf["arm"]["jerk_all"]["ratio_to_gt"]
            arm_j_seam = rl["arm"]["jerk_seam"]["ratio_to_gt"]
            arm_j_f30 = r1["arm"]["jerk_all"]["ratio_to_gt"]
            face_all = rf["face"]["all_rmse"]
            mouth_mse = rf["face"]["mouth_jaw_mse"]
            uf_j = rf["face"]["upper_face_jerk_ratio"]
            print(
                f"[Ep {epoch:03d}/{args.epochs} | {time.time()-t_start:6.1f}s | lr={scheduler.get_last_lr()[0]:.1e}] "
                f"loss={ep_loss/n_b:.4f} (g={ep_g/n_b:.4f} e={ep_e/n_b:.4f}) | "
                f"ROLL({eval_s:.1f}s): PCK={rf['pck_all']*100:.2f}% arm={arm_rms:.2f}deg fin={rf['pose_rms_deg']['finger']:.2f}deg "
                f"amp={rf['arm']['amp_pred_deg']:.1f}/{rf['arm']['amp_gt_deg']:.1f} | "
                f"jerk f30={arm_j_f30:.2f}x all={arm_j_all:.2f}x seam={arm_j_seam:.2f}x | "
                f"face={face_all:.4f} mouth={mouth_mse:.6f} uf_j={uf_j:.2f}x"
            )
            # Composite model selection: balance pose accuracy, natural amplitude (>=22.5), smoothness & mouth
            min_sel_ep = min(15, args.epochs)
            amp_pen = max(0.0, 23.0 - rf["arm"]["amp_pred_deg"]) * 1.5
            score = arm_rms + amp_pen + 8.0 * abs(arm_j_all - 0.85) + 100.0 * face_all + 250.0 * mouth_mse
            if (epoch >= min_sel_ep and score < best_score) or (best_score == 999999.0 and epoch == args.epochs):
                best_score = score
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "args": vars(args),
                        "model": model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "lat_stats": lat_stats,
                    },
                    save_dir / "latent_fm_best.pt",
                )

    # Final side-by-side benchmark using best EMA checkpoint
    ckpt = torch.load(save_dir / "latent_fm_best.pt", map_location=device)
    ema_model.load_state_dict(ckpt["ema_model"])

    baselines = evaluate_saved_baselines()
    final_results = {"baselines": baselines, "latent_fm": {}}

    print("\n================ SIDE-BY-SIDE 180-FRAME ROLLING BENCHMARK ================")
    for bname, brep in baselines.items():
        print(format_report_summary(bname.upper(), brep))

    for cfg, blend in ((1.0, 0), (1.0, 2), (1.0, 4), (1.25, 4), (1.35, 4)):
        pred_aa, pred_face, rep, eval_s = run_rolling_benchmark(
            ema_model, matcher, vae, lat_stats, ref, device,
            seeds=(144123, 244123), steps=args.sample_steps, cfg_scale=cfg,
            lookahead_blend_frames=blend,
        )
        tag = f"cfg_{cfg:.2f}_blend{blend}"
        final_results["latent_fm"][tag] = {"eval_seconds_8seqs": eval_s, "metrics": rep}
        print(format_report_summary(f"LATENT_FM ({tag}, {args.sample_steps} steps Heun, {eval_s:.2f}s for 8x180f)", rep))
        if cfg in (1.0, 1.35):
            np.save(save_dir / f"pred_aa_{tag}.npy", pred_aa)
            np.save(save_dir / f"pred_face_{tag}.npy", pred_face)

    with open(save_dir / "benchmark_comparison.json", "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nSaved best checkpoint, predictions, and comparison JSON to {save_dir}")


if __name__ == "__main__":
    main()
