"""Round 1: Zero-retraining inference sweep (steps/solver/blend/temp) + BVH export.

Evaluates beat_latent_fm_v1 across sampling step counts, solvers, causal
lookahead blend lengths, and initial noise temperatures, measures pure GPU
inference FPS, and exports canonical 15 FPS BVH files for Scott 93 and
Lawrence 94 (seed 144123) comparing GT, Official, E9, and LFM-v1.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import datasets.rotation_converter as rot_cvt
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS
from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from tools.eval_holistic_benchmark import (
    ARM_IDX,
    CLIP_NAMES,
    _aa_to_mat,
    _geodesic_deg,
    evaluate_predictions,
    load_benchmark_reference,
)
from tools.train_latent_fm import load_vae


@torch.no_grad()
def run_sweep_config(
    model, matcher, vae, lat_stats, ref, device,
    *, steps: int, solver: str, blend: int, noise_temp: float, cfg_scale: float = 1.0,
    seeds=(144123, 244123),
):
    ges_mean = torch.from_numpy(lat_stats["ges_lat_mean"]).to(device)
    ges_std = torch.from_numpy(lat_stats["ges_lat_std"]).to(device)
    exp_mean = torch.from_numpy(lat_stats["exp_lat_mean"]).to(device)
    exp_std = torch.from_numpy(lat_stats["exp_lat_std"]).to(device)
    face_mean = torch.from_numpy(ref["face_mean"]).to(device)
    face_std = torch.from_numpy(ref["face_std"]).to(device)

    mel_all = torch.from_numpy(ref["mel"]).to(device)
    hub_all = torch.from_numpy(ref["hubert"]).to(device)
    spk_all = torch.from_numpy(ref["speaker"]).to(device)

    pred_aa = np.zeros((len(seeds), 4, 180, 141), dtype=np.float32)
    pred_face = np.zeros((len(seeds), 4, 180, 51), dtype=np.float32)
    blend_n = max(0, min(4, int(blend)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    for s_idx, seed in enumerate(seeds):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        committed_6d = torch.zeros(4, 180, 47 * 6, device=device)
        committed_exp = torch.zeros(4, 180, 51, device=device)
        prev_la_6d = None
        prev_la_exp = None

        for k in range(16):
            mel_k, hub_k = mel_all[:, k], hub_all[:, k]
            if k == 0:
                pg = mg = pe = me = None
            else:
                hs = 10 * k
                gp_mu, _, _ = vae.encode_gesture(committed_6d[:, hs : hs + 20])
                ep_mu, _, _ = vae.encode_expression(committed_exp[:, hs : hs + 20])
                pg = torch.zeros(4, 9, vae.ges_latent_dim, device=device)
                pg[:, :5] = (gp_mu - ges_mean) / ges_std
                mg = torch.zeros(4, 9, 1, device=device)
                mg[:, :5] = 1.0
                pe = torch.zeros(4, 17, vae.exp_latent_dim, device=device)
                pe[:, :10] = (ep_mu - exp_mean) / exp_std
                me = torch.zeros(4, 17, 1, device=device)
                me[:, :10] = 1.0

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                zg, ze = matcher.sample(
                    model, (4, 9, vae.ges_latent_dim), (4, 17, vae.exp_latent_dim),
                    mel_k, hub_k, spk_all,
                    prefix_ges=pg, mask_ges=mg, prefix_exp=pe, mask_exp=me,
                    steps=steps, cfg_scale=cfg_scale, noise_temp=noise_temp,
                    solver=solver, generator=gen,
                )
            dec_6d = vae.decode_gesture(zg.float() * ges_std + ges_mean, target_len=34, pad=(1, 1))
            dec_exp = vae.decode_expression(ze.float() * exp_std + exp_mean, target_len=34, pad=(0, 0))

            if k == 0:
                committed_6d[:, :30] = dec_6d[:, :30]
                committed_exp[:, :30] = dec_exp[:, :30]
            else:
                c0 = 10 * k + 20
                new_6d = dec_6d[:, 20:30].clone()
                new_exp = dec_exp[:, 20:30].clone()
                if blend_n > 0 and prev_la_6d is not None:
                    tp = torch.linspace(1.0, blend_n, blend_n, device=device) / float(blend_n + 1)
                    wn = (0.5 - 0.5 * torch.cos(math.pi * tp)).view(1, blend_n, 1)
                    new_6d[:, :blend_n] = (1.0 - wn) * prev_la_6d[:, :blend_n] + wn * new_6d[:, :blend_n]
                    new_exp[:, :blend_n] = (1.0 - wn) * prev_la_exp[:, :blend_n] + wn * new_exp[:, :blend_n]
                committed_6d[:, c0 : c0 + 10] = new_6d
                committed_exp[:, c0 : c0 + 10] = new_exp
            prev_la_6d = dec_6d[:, 30:34].clone()
            prev_la_exp = dec_exp[:, 30:34].clone()

        pred_aa[s_idx] = vae.flat_6d_to_axis_angle(committed_6d).cpu().numpy()
        pred_face[s_idx] = (committed_exp * face_std + face_mean).cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    gpu_s = time.time() - t0
    rep = evaluate_predictions(pred_aa, pred_face, ref["gt_aa"], ref["gt_face"])
    # Diversity between seed 0 and seed 1
    m0 = _aa_to_mat(torch.from_numpy(pred_aa[0]).double())
    m1 = _aa_to_mat(torch.from_numpy(pred_aa[1]).double())
    d = _geodesic_deg(m0, m1)
    arm_div = float(torch.sqrt(d[:, :, ARM_IDX].square().mean()).item())
    return pred_aa, pred_face, rep, gpu_s, arm_div


def write_canonical_bvh(aa_seq: np.ndarray, template_bvh: Path, out_bvh: Path, fps: float = 15.0) -> None:
    """Convert raw axis-angle [T, 141] (rad) into a valid 15 FPS BEAT BVH file."""
    with open(template_bvh, "r", encoding="utf-8") as f:
        lines = f.readlines()
    motion_idx = next(i for i, ln in enumerate(lines) if ln.strip() == "MOTION")
    header = lines[: motion_idx + 1]
    first_frame_idx = motion_idx + 3
    base_row = np.fromstring(lines[first_frame_idx], dtype=np.float64, sep=" ")

    T = aa_seq.shape[0]
    aa_t = torch.from_numpy(aa_seq.astype(np.float64)).reshape(T, 47, 3)
    mats = rot_cvt.axis_angle_to_matrix(aa_t)
    euler_deg = (rot_cvt.matrix_to_euler_angles(mats, "XYZ") * (180.0 / math.pi)).reshape(T, 141).numpy()

    out_bvh.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bvh, "w", encoding="utf-8") as f:
        f.writelines(header)
        f.write(f"Frames: {T}\n")
        f.write(f"Frame Time: {1.0 / fps:.6f}\n")
        for t in range(T):
            row = base_row.copy()
            # Keep hips translation neutral at template rest pose
            row[list(CANONICAL_SPINE_NECK_141_CHANNELS)] = euler_deg[t]
            f.write(" ".join(f"{x:.6f}" for x in row) + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = load_benchmark_reference()
    vae, _ = load_vae(Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), device)
    ck = torch.load("checkpoints/beat/beat_latent_fm_v1/latent_fm_best.pt", map_location=device)
    model = DirectedLatentFlowModel(ges_latent_dim=64, exp_latent_dim=32).to(device)
    model.load_state_dict(ck["ema_model"])
    model.eval()
    matcher = LatentFlowMatcher()
    lat_stats = ck["lat_stats"]

    # Warmup
    _ = run_sweep_config(model, matcher, vae, lat_stats, ref, device, steps=5, solver="euler", blend=0, noise_temp=1.0, seeds=(144123, 244123))

    configs = [
        ("heun25_b0_t1.00", dict(steps=25, solver="heun", blend=0, noise_temp=1.00)),
        ("heun25_b2_t1.00", dict(steps=25, solver="heun", blend=2, noise_temp=1.00)),
        ("heun25_b3_t1.00", dict(steps=25, solver="heun", blend=3, noise_temp=1.00)),
        ("heun25_b4_t1.00", dict(steps=25, solver="heun", blend=4, noise_temp=1.00)),
        ("heun10_b4_t1.00", dict(steps=10, solver="heun", blend=4, noise_temp=1.00)),
        ("heun05_b4_t1.00", dict(steps=5, solver="heun", blend=4, noise_temp=1.00)),
        ("euler10_b4_t1.00", dict(steps=10, solver="euler", blend=4, noise_temp=1.00)),
        ("euler05_b4_t1.00", dict(steps=5, solver="euler", blend=4, noise_temp=1.00)),
        ("heun10_b4_t0.85", dict(steps=10, solver="heun", blend=4, noise_temp=0.85)),
        ("heun10_b4_t0.70", dict(steps=10, solver="heun", blend=4, noise_temp=0.70)),
        ("heun10_b4_t0.50", dict(steps=10, solver="heun", blend=4, noise_temp=0.50)),
    ]

    print(f"{'Config':18s} | {'NFE':>3s} | {'FPS(b4)':>7s} | {'PCK':>6s} | {'ArmRMS':>6s} | {'FinRMS':>6s} | {'Amp':>5s} | {'J_all':>5s} | {'J_int':>5s} | {'J_sea':>5s} | {'MouthMSE':>8s} | {'UF_J':>5s} | {'ArmDiv':>6s}")
    print("-" * 125)
    sweep_out = {}
    best_bvh_aa = None

    for name, kw in configs:
        pred_aa, pred_face, rep, gpu_s, arm_div = run_sweep_config(
            model, matcher, vae, lat_stats, ref, device, **kw
        )
        nfe = kw["steps"] * (2 if kw["solver"] == "heun" else 1)
        # 2 seeds x 4 clips x 180 frames = 1440 frames generated
        fps = 1440.0 / max(gpu_s, 1e-6)
        rf = rep["full"]
        rl = rep["later150"]
        print(
            f"{name:18s} | {nfe:3d} | {fps:7.1f} | {rf['pck_all']*100:5.2f}% | "
            f"{rf['pose_rms_deg']['arm']:6.2f} | {rf['pose_rms_deg']['finger']:6.2f} | "
            f"{rf['arm']['amp_pred_deg']:5.2f} | {rf['arm']['jerk_all']['ratio_to_gt']:4.2f}x | "
            f"{rl['arm']['jerk_intra']['ratio_to_gt']:4.2f}x | {rl['arm']['jerk_seam']['ratio_to_gt']:4.2f}x | "
            f"{rf['face']['mouth_jaw_mse']:8.6f} | {rf['face']['upper_face_jerk_ratio']:4.2f}x | {arm_div:6.2f}"
        )
        sweep_out[name] = {
            "config": kw,
            "nfe_per_win": nfe,
            "gpu_seconds_8seqs": gpu_s,
            "fps_batch4": fps,
            "arm_diversity_deg": arm_div,
            "full": rf,
            "first30": rep["first30"],
            "later150": rl,
        }
        if name == "heun10_b4_t0.85":
            best_bvh_aa = pred_aa

    out_dir = Path("logs/c010_round1_lfm_sweep_20261126")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(sweep_out, f, indent=2)

    # Export side-by-side canonical 15 FPS BVH files for visual inspection (Scott 93 & Lawrence 94, seed 144123)
    bdir = Path("bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01")
    raw_ref = np.load(bdir / "score_reference.npz")
    e9_win = np.load(bdir / "e9_windows.npy")
    e9_seq = np.concatenate([e9_win[:, :, 0, :30, :]] + [e9_win[:, :, k, 20:30, :] for k in range(1, 16)], axis=2)
    e9_aa = e9_seq[..., :141] * np.maximum(ref["aa_std"], 1e-2) + ref["aa_mean"]

    off_win = np.load(bdir / "official_windows.npy")
    off_seq = np.concatenate([off_win[:, :, 0, :30, :]] + [off_win[:, :, k, 4:34, :] for k in range(1, 6)], axis=2)
    off_aa = off_seq[..., :141] * np.maximum(raw_ref["official_aa_std"].astype(np.float32), 1e-2) + raw_ref["official_aa_mean"].astype(np.float32)

    lfm_b4_aa = np.load("checkpoints/beat/beat_latent_fm_v1/pred_aa_cfg_1.00_blend4.npy")

    bvh_out_dir = Path("bvh_output/latent_fm_v1_compare")
    templates = {
        0: ("2_scott_0_93_93", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.bvh")),
        2: ("4_lawrence_0_94_94", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/4/4_lawrence_0_94_94.bvh")),
    }
    exported = []
    for clip_idx, (cname, tpl) in templates.items():
        if not tpl.exists():
            print(f"[WARN] Template missing: {tpl}")
            continue
        for label, arr in [
            ("gt", ref["gt_aa"][clip_idx]),
            ("official_s144123", off_aa[0, clip_idx]),
            ("e9_s144123", e9_aa[0, clip_idx]),
            ("lfm_v1_heun25_b4_s144123", lfm_b4_aa[0, clip_idx]),
            ("lfm_v1_heun10_b4_t085_s144123", best_bvh_aa[0, clip_idx]),
        ]:
            out_path = bvh_out_dir / f"{cname}_{label}.bvh"
            write_canonical_bvh(arr, tpl, out_path, fps=15.0)
            exported.append(str(out_path))
    print(f"\nExported {len(exported)} BVH files to {bvh_out_dir}:")
    for p in exported:
        print(" ", p)


if __name__ == "__main__":
    main()
