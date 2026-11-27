"""Train and validate the Two-Stream Temporal 1D-Conv Motion VAE on BEAT train split.

Strict data hygiene:
- Trains ONLY on BEAT train LMDB (38,468 windows, 4 English speakers).
- Evaluates on the 4 held-out open validation recordings in score_reference.npz
  (180-frame continuous sequences AND 34-frame window reconstruction) for:
    1) Clean reconstruction fidelity (PCK, pose RMS, peak speed, jerk, face MSE)
    2) Anti-jitter structural noise immunity (injecting Gaussian noise std=0.05..0.30
       directly into latent space before decoding).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import lmdb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import datasets.rotation_converter as rot_cvt
from models.temporal_motion_vae import (
    HolisticTemporalVAE,
    compute_so3_kinematics,
    kl_divergence_loss,
)
from tools.eval_holistic_benchmark import (
    ARM_IDX,
    MOUTH_JAW_IDX,
    TORSO_IDX,
    evaluate_predictions,
    format_report_summary,
    load_benchmark_reference,
)
from utils.beat_fk import BeatUpperBodyFK, ELBOW_CANON_IDX, FINGERTIP_CANON_IDX, WRIST_CANON_IDX

CACHE_ROOT = Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4")


def load_train_motions_to_ram(cache_root: Path = CACHE_ROOT):
    """Preload all 38,468 training gesture (raw axis-angle) and normalized facial windows."""
    t0 = time.time()
    train_dir = cache_root / "train"
    aa_mean = np.load(train_dir / "axis_angle_mean.npy").astype(np.float32)
    aa_std = np.maximum(np.load(train_dir / "axis_angle_std.npy").astype(np.float32), 1e-2)
    face_mean = np.load(train_dir / "facial52" / "json_mean.npy").astype(np.float32)
    face_std = np.load(train_dir / "facial52" / "json_std.npy").astype(np.float32)

    lmdb_path = str(train_dir / "bvh_rot_cache_len34_stride10")
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=True)
    with env.begin(write=False) as txn:
        n = txn.stat()["entries"]
        aa_all = np.empty((n, 34, 141), dtype=np.float32)
        face_all = np.empty((n, 34, 51), dtype=np.float32)
        cursor = txn.cursor()
        for idx, (_, val) in enumerate(cursor):
            obj = pickle.loads(val)
            # obj[1]: normalized axis-angle [34, 141]; obj[4]: normalized facial [34, 51]
            aa_all[idx] = obj[1].astype(np.float32) * aa_std + aa_mean
            face_all[idx] = obj[4].astype(np.float32)
    env.close()
    print(f"[Data] Preloaded {n} train windows in {time.time() - t0:.1f}s "
          f"(aa: {aa_all.nbytes / 1e6:.0f} MB, face: {face_all.nbytes / 1e6:.0f} MB)")
    return aa_all, face_all, aa_mean, aa_std, face_mean, face_std


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)


@torch.no_grad()
def evaluate_vae_on_benchmark(
    model: HolisticTemporalVAE,
    ref: dict,
    device: torch.device,
    noise_stds=(0.0, 0.05, 0.10, 0.20, 0.30),
    seed: int = 144123,
):
    model.eval()
    gt_aa_t = torch.from_numpy(ref["gt_aa"]).to(device)  # [4, 180, 141]
    gt_face_raw = ref["gt_face"]                         # [4, 180, 51]
    face_mean = torch.from_numpy(ref["face_mean"]).to(device)
    face_std = torch.from_numpy(ref["face_std"]).to(device)
    gt_face_norm = (torch.from_numpy(gt_face_raw).to(device) - face_mean) / face_std

    gt_6d = model.axis_angle_to_6d_flat(gt_aa_t)  # [4, 180, 282]

    # Measure latent distribution stats on continuous 180-frame validation sequences
    g_mu, g_logvar, g_pad = model.encode_gesture(gt_6d)
    e_mu, e_logvar, e_pad = model.encode_expression(gt_face_norm)
    latent_stats = {
        "ges_mu_std": float(g_mu.std().item()),
        "ges_mu_mean": float(g_mu.mean().item()),
        "ges_post_std": float(torch.exp(0.5 * g_logvar).mean().item()),
        "exp_mu_std": float(e_mu.std().item()),
        "exp_mu_mean": float(e_mu.mean().item()),
        "exp_post_std": float(torch.exp(0.5 * e_logvar).mean().item()),
    }

    results = {"latent_stats": latent_stats, "continuous_180": {}}
    gen = torch.Generator(device=device)

    for sigma in noise_stds:
        gen.manual_seed(seed)
        if sigma > 0:
            # Scale noise relative to latent std so sigma=0.10 means 10% relative latent error
            g_noise = torch.randn(g_mu.shape, generator=gen, device=device, dtype=g_mu.dtype) * (sigma * g_mu.std())
            e_noise = torch.randn(e_mu.shape, generator=gen, device=device, dtype=e_mu.dtype) * (sigma * e_mu.std())
        else:
            g_noise = 0.0
            e_noise = 0.0

        g_rec_6d = model.decode_gesture(g_mu + g_noise, target_len=180, pad=g_pad)
        e_rec_norm = model.decode_expression(e_mu + e_noise, target_len=180, pad=e_pad)

        pred_aa = model.flat_6d_to_axis_angle(g_rec_6d).cpu().numpy()
        pred_face = (e_rec_norm * face_std + face_mean).cpu().numpy()
        rep = evaluate_predictions(pred_aa, pred_face, ref["gt_aa"], ref["gt_face"])
        results["continuous_180"][f"noise_{sigma:.2f}"] = rep

    # Also test stride-10 34-frame window encoding/decoding (exact rolling inference shape)
    pred_aa_w = np.zeros_like(ref["gt_aa"])
    pred_face_w = np.zeros_like(ref["gt_face"])
    for k in range(16):
        s = k * 10
        e = min(s + 34, 180)
        w_len = e - s
        g_in = gt_6d[:, s:e]
        e_in = gt_face_norm[:, s:e]
        if w_len < 34:
            # Pad tail to 34 with replicate
            g_in = F.pad(g_in.transpose(1, 2), (0, 34 - w_len), mode="replicate").transpose(1, 2)
            e_in = F.pad(e_in.transpose(1, 2), (0, 34 - w_len), mode="replicate").transpose(1, 2)
        g_m, _, gp = model.encode_gesture(g_in)
        e_m, _, ep = model.encode_expression(e_in)
        g_out = model.flat_6d_to_axis_angle(model.decode_gesture(g_m, target_len=34, pad=gp)).cpu().numpy()
        e_out = (model.decode_expression(e_m, target_len=34, pad=ep) * face_std + face_mean).cpu().numpy()
        if k == 0:
            pred_aa_w[:, :30] = g_out[:, :30]
            pred_face_w[:, :30] = e_out[:, :30]
        else:
            c0 = s + 20
            c1 = min(c0 + 10, 180)
            take = c1 - c0
            pred_aa_w[:, c0:c1] = g_out[:, 20 : 20 + take]
            pred_face_w[:, c0:c1] = e_out[:, 20 : 20 + take]
    results["windowed_34_clean"] = evaluate_predictions(pred_aa_w, pred_face_w, ref["gt_aa"], ref["gt_face"])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--kl_weight", type=float, default=2e-4)
    parser.add_argument("--fk_weight", type=float, default=0.0)
    parser.add_argument("--ges_latent_dim", type=int, default=64)
    parser.add_argument("--ges_hidden_dim", type=int, default=256)
    parser.add_argument("--exp_latent_dim", type=int, default=32)
    parser.add_argument("--exp_hidden_dim", type=int, default=160)
    parser.add_argument("--ges_downsample", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="checkpoints/beat/beat_temporal_vae_v1")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    aa_all, face_all, aa_mean, aa_std, face_mean, face_std = load_train_motions_to_ram()
    ref = load_benchmark_reference()

    # Keep 1.0 GB dataset directly on GPU for fast zero-copy epoch slicing
    n_samples = aa_all.shape[0]
    aa_gpu = torch.from_numpy(aa_all).to(device)
    face_gpu = torch.from_numpy(face_all).to(device)
    del aa_all, face_all
    steps_per_epoch = n_samples // args.batch_size

    model = HolisticTemporalVAE(
        num_joints=47,
        expression_dim=51,
        ges_latent_dim=args.ges_latent_dim,
        exp_latent_dim=args.exp_latent_dim,
        ges_hidden_dim=args.ges_hidden_dim,
        exp_hidden_dim=args.exp_hidden_dim,
        ges_downsample=args.ges_downsample,
        exp_downsample=2,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()

    fk_module = BeatUpperBodyFK().to(device) if args.fk_weight > 0 else None
    fk_joint_w = torch.ones(47, device=device)
    fk_joint_w[ELBOW_CANON_IDX + WRIST_CANON_IDX] = 3.0
    fk_joint_w[FINGERTIP_CANON_IDX] = 2.0
    fk_joint_w = fk_joint_w / fk_joint_w.mean()

    n_params_ges = sum(p.numel() for p in model.gesture_vae.parameters())
    n_params_exp = sum(p.numel() for p in model.expression_vae.parameters())
    print(f"[Model] GestureVAE: {n_params_ges/1e6:.2f}M params (z={args.ges_latent_dim}, h={args.ges_hidden_dim}, ds={args.ges_downsample}) "
          f"| ExpressionVAE: {n_params_exp/1e6:.2f}M params | fk_weight={args.fk_weight}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(500, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Joint weights: emphasize arms (3x) and torso (1.5x)
    joint_w = torch.ones(47, device=device)
    joint_w[ARM_IDX] = 3.0
    joint_w[TORSO_IDX] = 1.5
    joint_w = joint_w / joint_w.mean()

    # Expression channel weights: emphasize mouth/jaw (2x)
    face_w = torch.ones(51, device=device)
    face_w[MOUTH_JAW_IDX] = 2.0
    face_w = face_w / face_w.mean()
    face_std_t = torch.from_numpy(face_std).to(device)

    global_step = 0
    t_train = time.time()
    best_arm_rms = 999.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        # KL warmup over first 10 epochs so encoder learns sharp kinematics first
        kl_beta = args.kl_weight * min(1.0, epoch / 10.0)
        ep_losses = {"g_geo": 0.0, "g_vel": 0.0, "g_jerk": 0.0, "e_rec": 0.0, "kl": 0.0}
        n_batches = 0

        perm = torch.randperm(n_samples, device=device)
        for step_idx in range(steps_per_epoch):
            idx = perm[step_idx * args.batch_size : (step_idx + 1) * args.batch_size]
            aa_batch = aa_gpu[idx]        # [B, 34, 141] raw rad
            face_batch = face_gpu[idx]    # [B, 34, 51] normalized

            rot6d_gt = model.axis_angle_to_6d_flat(aa_batch)         # [B, 34, 282]
            out = model(rot6d_gt, face_batch, deterministic=False)

            # --- Gesture losses ---
            g_rec_6d = out["ges_recon_6d"]
            # 1) 6D L1 loss for fast stable gradients
            loss_6d = F.smooth_l1_loss(g_rec_6d, rot6d_gt, beta=0.05)

            # 2) Exact SO(3) geodesic & angular kinematics
            gt_mats = model.flat_6d_to_matrix(rot6d_gt)
            rec_mats = model.flat_6d_to_matrix(g_rec_6d)
            pose_frob = (rec_mats - gt_mats).square().sum(dim=(-2, -1))  # [B, T, 47]
            loss_geo = (pose_frob * joint_w).mean()

            gt_v, gt_a, gt_j = compute_so3_kinematics(gt_mats)
            rec_v, rec_a, rec_j = compute_so3_kinematics(rec_mats)
            loss_g_vel = ((rec_v - gt_v).square().sum(dim=-1) * joint_w).mean()
            loss_g_acc = ((rec_a - gt_a).square().sum(dim=-1) * joint_w).mean()
            loss_g_jerk = ((rec_j - gt_j).square().sum(dim=-1) * joint_w).mean()
            loss_g_kl = kl_divergence_loss(out["ges_mu"], out["ges_logvar"])

            loss_fk = g_rec_6d.new_zeros(())
            if fk_module is not None:
                # 3D joint positions in meters (cm / 100)
                gt_pos = fk_module(gt_mats) * 0.01
                rec_pos = fk_module(rec_mats) * 0.01
                pos_err = ((rec_pos - gt_pos).square().sum(dim=-1) * fk_joint_w).mean()
                pv_err = (((rec_pos[:, 1:] - rec_pos[:, :-1]) - (gt_pos[:, 1:] - gt_pos[:, :-1])).square().sum(dim=-1) * fk_joint_w).mean()
                pa_err = (((rec_pos[:, 2:] - 2 * rec_pos[:, 1:-1] + rec_pos[:, :-2]) - (gt_pos[:, 2:] - 2 * gt_pos[:, 1:-1] + gt_pos[:, :-2])).square().sum(dim=-1) * fk_joint_w).mean()
                loss_fk = args.fk_weight * (10.0 * pos_err + 40.0 * pv_err + 20.0 * pa_err)

            loss_ges = (
                2.0 * loss_6d
                + 5.0 * loss_geo
                + 25.0 * loss_g_vel
                + 15.0 * loss_g_acc
                + 5.0 * loss_g_jerk
                + loss_fk
                + kl_beta * loss_g_kl
            )

            # --- Expression losses (in raw blendshape units for physical fidelity) ---
            e_rec_raw = out["exp_recon_norm"] * face_std_t
            e_gt_raw = face_batch * face_std_t
            loss_e_rec = ((e_rec_raw - e_gt_raw).square() * face_w).mean()
            e_rv = e_rec_raw[:, 1:] - e_rec_raw[:, :-1]
            e_gv = e_gt_raw[:, 1:] - e_gt_raw[:, :-1]
            e_ra = e_rv[:, 1:] - e_rv[:, :-1]
            e_ga = e_gv[:, 1:] - e_gv[:, :-1]
            e_rj = e_ra[:, 1:] - e_ra[:, :-1]
            e_gj = e_ga[:, 1:] - e_ga[:, :-1]
            loss_e_vel = ((e_rv - e_gv).square() * face_w).mean()
            loss_e_acc = ((e_ra - e_ga).square() * face_w).mean()
            loss_e_jerk = ((e_rj - e_gj).square() * face_w).mean()
            loss_e_kl = kl_divergence_loss(out["exp_mu"], out["exp_logvar"])

            loss_exp = (
                100.0 * loss_e_rec
                + 200.0 * loss_e_vel
                + 100.0 * loss_e_acc
                + 30.0 * loss_e_jerk
                + kl_beta * loss_e_kl
            )

            loss = loss_ges + loss_exp
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            ema_decay = min(0.999, (1 + global_step) / (10 + global_step))
            update_ema(ema_model, model, ema_decay)

            ep_losses["g_geo"] += float(loss_geo.item())
            ep_losses["g_vel"] += float(loss_g_vel.item())
            ep_losses["g_jerk"] += float(loss_g_jerk.item())
            ep_losses["e_rec"] += float(loss_e_rec.item())
            ep_losses["kl"] += float((loss_g_kl + loss_e_kl).item())
            n_batches += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            val_res = evaluate_vae_on_benchmark(ema_model, ref, device, noise_stds=(0.0, 0.15))
            c0 = val_res["continuous_180"]["noise_0.00"]["full"]
            c15 = val_res["continuous_180"]["noise_0.15"]["full"]
            arm_rms = c0["pose_rms_deg"]["arm"]
            print(
                f"[Ep {epoch:02d}/{args.epochs} | {time.time()-t_train:5.1f}s | lr={scheduler.get_last_lr()[0]:.1e}] "
                f"geo={ep_losses['g_geo']/n_batches:.4f} kl={ep_losses['kl']/n_batches:.2f} | "
                f"VAL clean: arm_rms={arm_rms:.2f}deg fin={c0['pose_rms_deg']['finger']:.2f}deg "
                f"arm_jerk={c0['arm']['jerk_all']['ratio_to_gt']:.2f}x peak={c0['arm']['peak_speed_retention']*100:.1f}% "
                f"face={c0['face']['all_rmse']:.4f} mouth_mse={c0['face']['mouth_jaw_mse']:.6f} | "
                f"VAL noise15%: arm_jerk={c15['arm']['jerk_all']['ratio_to_gt']:.2f}x"
            )
            if arm_rms < best_arm_rms:
                best_arm_rms = arm_rms
                torch.save(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "args": vars(args),
                        "model": model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "aa_mean": aa_mean,
                        "aa_std": aa_std,
                        "face_mean": face_mean,
                        "face_std": face_std,
                    },
                    save_dir / "vae_best.pt",
                )

    # Full final evaluation with EMA best checkpoint
    ckpt = torch.load(save_dir / "vae_best.pt", map_location=device)
    ema_model.load_state_dict(ckpt["ema_model"])
    final_eval = evaluate_vae_on_benchmark(
        ema_model, ref, device, noise_stds=(0.0, 0.05, 0.10, 0.20, 0.30)
    )
    print("\n================ FINAL VAE BENCHMARK (EMA BEST) ================")
    print("Latent stats:", json.dumps(final_eval["latent_stats"], indent=2))
    for k, rep in final_eval["continuous_180"].items():
        print(format_report_summary(f"VAE continuous_180 ({k})", rep))
    print(format_report_summary("VAE windowed_34 (clean)", final_eval["windowed_34_clean"]))

    with open(save_dir / "vae_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(final_eval, f, indent=2)
    print(f"\nSaved checkpoint & report to {save_dir}")


if __name__ == "__main__":
    main()
