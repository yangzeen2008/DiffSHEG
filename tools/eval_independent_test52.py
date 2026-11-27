"""Frozen One-Shot Independent 52-Clip Test-Set Evaluation (4 Speech + 48 Conversations).

Strictly evaluates FROZEN checkpoints with ZERO training or hyperparameter tuning on test:
  - FM_E9        (raw 141D axis-angle + 51D face, RK4/25 = 100 NFE/win, zero postproc)
  - LFM_v1_b4    (4x VAE v1, Global AdaLN, Heun10 = 20 NFE/win, causal 4-frame blend)
  - LFM_v3c_b0   (2x FK-VAE v3, Global AdaLN, Heun10 = 20 NFE/win, ZERO postproc)
  - LFM_v3c_c155 (2x FK-VAE v3, Global AdaLN, Heun10 = 20 NFE/win, cfg=1.55, blend4)
  - LFM_v4d4_c135(4x VAE v1, Per-Token Audio+Expr AdaLN, Heun10 = 20 NFE/win, cfg=1.35, blend4)

Stratifies results cleanly into:
  1) 4 Held-Out Speech recordings (prompt group 9_9, 4 speakers x 2 seeds = 8 seqs)
  2) 48 Held-Out Conversation recordings (out-of-domain cross-scene! 48 x 2 seeds = 96 seqs)
  3) All 52 Independent Test recordings combined (104 seqs = 18,720 frames) + per-speaker breakdown.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoFeatureExtractor, HubertModel

import datasets.rotation_converter as rot_cvt
from models.flow_matching import FlowMatching
from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from preprocess_beat import (
    RAW_DIR,
    SPEAKER_IDS,
    _read_bvh_motion,
    _target_times,
    collect_clips,
    resample_facial_json,
    split_clips,
)
from runner import build_models
from tools.auto_jitter_judge import judge_candidate
from tools.eval_holistic_benchmark import evaluate_predictions
from tools.train_latent_fm import load_vae
from utils.audio_conditioning import build_legacy_windowed_conditions, load_audio_16k
from utils.beat_fk import BeatUpperBodyFK

CACHE_ROOT = Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train")
OUT_DIR = Path("logs/c010_independent_test52")
SEEDS = (144123, 244123)
SPEAKER_MAP = {"1": 0, "2": 1, "3": 2, "4": 3}
SPEAKER_NAMES = {0: "Wayne", 1: "Scott", 2: "Solomon", 3: "Lawrence"}


def prepare_test52_dataset(device: torch.device) -> Dict:
    """Build or load cached bitwise-aligned 52-clip test GT and 16x34 audio conditions."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "test52_conditions_and_gt.npz"
    meta_path = OUT_DIR / "test52_manifest.json"

    aa_mean = np.load(CACHE_ROOT / "axis_angle_mean.npy").astype(np.float32)
    aa_std = np.maximum(np.load(CACHE_ROOT / "axis_angle_std.npy").astype(np.float32), 1e-2)
    face_mean = np.load(CACHE_ROOT / "facial52" / "json_mean.npy").astype(np.float32)
    face_std = np.load(CACHE_ROOT / "facial52" / "json_std.npy").astype(np.float32)

    if cache_path.exists() and meta_path.exists():
        print(f"[Data] Loading cached 52-clip test set from {cache_path}")
        d = np.load(cache_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "gt_aa": d["gt_aa"],
            "gt_face": d["gt_face"],
            "mel": d["mel"],
            "hubert": d["hubert"],
            "speaker": d["speaker"],
            "is_speech": d["is_speech"],
            "meta": meta,
            "aa_mean": aa_mean,
            "aa_std": aa_std,
            "face_mean": face_mean,
            "face_std": face_std,
        }

    t0 = time.time()
    all_clips = collect_clips(SPEAKER_IDS, RAW_DIR)
    _, _, test_clips = split_clips(all_clips)
    assert len(test_clips) == 52, f"Expected 52 test clips, got {len(test_clips)}"

    print("[Data] Loading local cached facebook/hubert-large-ls960-ft on GPU...")
    processor = AutoFeatureExtractor.from_pretrained("facebook/hubert-large-ls960-ft", local_files_only=True)
    hubert_model = HubertModel.from_pretrained("facebook/hubert-large-ls960-ft", local_files_only=True).to(device).eval()

    n = len(test_clips)
    gt_aa = np.zeros((n, 180, 141), dtype=np.float32)
    gt_face = np.zeros((n, 180, 51), dtype=np.float32)
    mel_all = np.zeros((n, 16, 34, 128), dtype=np.float32)
    hub_all = np.zeros((n, 16, 34, 1024), dtype=np.float16)
    spk_all = np.zeros((n,), dtype=np.int64)
    is_speech = np.zeros((n,), dtype=np.bool_)
    manifest = []

    for i, bvh_str in enumerate(test_clips):
        bvh_p = Path(bvh_str)
        stem = bvh_p.stem
        sid_str = bvh_p.parent.name
        spk_id = SPEAKER_MAP[sid_str]
        rec_type = stem.split("_")[2]  # '0' = speech, '1' = conversation
        wav_p = bvh_p.with_suffix(".wav")
        jsn_p = bvh_p.with_suffix(".json")

        # 1. Exact 15 FPS BVH -> 141D axis-angle
        motion, src_fps = _read_bvh_motion(str(bvh_p))
        n_bvh_15 = int(round((motion.shape[0] / src_fps) * 15.0))
        audio_16k = load_audio_16k(str(wav_p), 16000)
        n_aud_15 = int(audio_16k.size * 15 // 16000)
        face_out, _ = resample_facial_json(str(jsn_p), 15.0, min(n_bvh_15, n_aud_15))
        n_avail = min(n_bvh_15, n_aud_15, len(face_out["frames"]))

        # Use standard start_frame=100 whenever >= 284 frames available (else centered)
        start_f = 100 if n_avail >= 284 else max(0, (n_avail - 184) // 2)
        if start_f + 184 > n_avail:
            raise RuntimeError(f"Clip {stem} too short: n_avail={n_avail}")

        times = _target_times(n_avail, 15.0)
        idx = np.clip(np.rint(times * src_fps).astype(np.int64), 0, motion.shape[0] - 1)
        euler_deg = motion[idx][start_f : start_f + 180].reshape(180, 47, 3)
        mats = rot_cvt.euler_angles_to_matrix(torch.from_numpy(np.deg2rad(euler_deg)), "XYZ")
        gt_aa[i] = rot_cvt.matrix_to_axis_angle(mats).numpy().reshape(180, 141).astype(np.float32)

        face_arr = np.asarray([f["weights"] for f in face_out["frames"]], dtype=np.float32)
        gt_face[i] = face_arr[start_f : start_f + 180]

        # 2. Exact 16x34 windowed Mel + HuBERT
        src_frames = [start_f + 10 * k for k in range(16)]
        conds = build_legacy_windowed_conditions(
            audio_16k, src_frames, processor=processor, model=hubert_model,
            device=device, batch_size=16, tail_padding="zero",
        )
        mel_all[i] = conds["mel"].astype(np.float32)
        hub_all[i] = conds["hubert"].cpu().numpy().astype(np.float16)
        spk_all[i] = spk_id
        is_speech[i] = (rec_type == "0")
        manifest.append({
            "index": i,
            "clip": stem,
            "speaker_id": spk_id,
            "speaker_name": SPEAKER_NAMES[spk_id],
            "type": "speech" if rec_type == "0" else "conversation",
            "start_frame": start_f,
            "total_15fps_frames": n_avail,
        })
        if (i + 1) % 13 == 0 or i == n - 1:
            print(f"  [Data] Prepared {i+1:02d}/{n} clips ({time.time()-t0:.1f}s)")

    del hubert_model, processor
    torch.cuda.empty_cache()

    np.savez_compressed(
        cache_path,
        gt_aa=gt_aa, gt_face=gt_face, mel=mel_all, hubert=hub_all,
        speaker=spk_all, is_speech=is_speech,
    )
    meta_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Data] Saved 52-clip independent test cache in {time.time()-t0:.1f}s")
    return {
        "gt_aa": gt_aa, "gt_face": gt_face, "mel": mel_all, "hubert": hub_all,
        "speaker": spk_all, "is_speech": is_speech, "meta": manifest,
        "aa_mean": aa_mean, "aa_std": aa_std, "face_mean": face_mean, "face_std": face_std,
    }


@torch.no_grad()
def run_lfm_test52(
    name: str,
    vae_ckpt: Path,
    lfm_ckpt: Path,
    data: Dict,
    device: torch.device,
    *,
    steps: int = 10,
    cfg_scale: float = 1.0,
    blend: int = 4,
    batch_size: int = 13,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Batched rolling 180-frame inference over all 52 clips x 2 seeds."""
    vae, _ = load_vae(vae_ckpt, device)
    ck = torch.load(lfm_ckpt, map_location=device)
    largs = ck.get("args", {})
    ges_ds = int(vae.ges_downsample)
    model = DirectedLatentFlowModel(
        ges_latent_dim=vae.ges_latent_dim,
        exp_latent_dim=vae.exp_latent_dim,
        num_speakers=30,
        exp_dim=256, exp_layers=6, exp_heads=4,
        ges_dim=384, ges_layers=8, ges_heads=6,
        dropout=float(largs.get("dropout", 0.05)),
        attn_type=str(largs.get("attn_type", "rope_conformer")),
        use_expr_to_ges=not bool(largs.get("no_expr_to_ges", False)),
        pred_type=str(largs.get("pred_type", "x0")),
        ges_downsample=ges_ds,
        per_token_cond=bool(largs.get("per_token_cond", False)),
    ).to(device)
    model.load_state_dict(ck["ema_model"])
    model.eval()
    matcher = LatentFlowMatcher(pred_type=str(largs.get("pred_type", "x0")))
    lat_stats = ck["lat_stats"]

    ges_mean = torch.from_numpy(lat_stats["ges_lat_mean"]).to(device)
    ges_std = torch.from_numpy(lat_stats["ges_lat_std"]).to(device)
    exp_mean = torch.from_numpy(lat_stats["exp_lat_mean"]).to(device)
    exp_std = torch.from_numpy(lat_stats["exp_lat_std"]).to(device)
    face_mean = torch.from_numpy(data["face_mean"]).to(device)
    face_std = torch.from_numpy(data["face_std"]).to(device)

    t_ges = 17 if ges_ds == 2 else 9
    t_ges_pref = 10 if ges_ds == 2 else 5
    ges_pad = (0, 0) if ges_ds == 2 else (1, 1)
    blend_n = max(0, min(4, int(blend)))

    n_clips = data["gt_aa"].shape[0]
    pred_aa = np.zeros((len(SEEDS), n_clips, 180, 141), dtype=np.float32)
    pred_face = np.zeros((len(SEEDS), n_clips, 180, 51), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    for s_idx, seed in enumerate(SEEDS):
        for b0 in range(0, n_clips, batch_size):
            b1 = min(b0 + batch_size, n_clips)
            B = b1 - b0
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) + b0 * 97)

            mel_b = torch.from_numpy(data["mel"][b0:b1]).to(device)
            hub_b = torch.from_numpy(data["hubert"][b0:b1]).to(device, dtype=torch.float32)
            spk_b = torch.from_numpy(data["speaker"][b0:b1]).to(device)

            committed_6d = torch.zeros(B, 180, 47 * 6, device=device)
            committed_exp = torch.zeros(B, 180, 51, device=device)
            prev_la_6d = None
            prev_la_exp = None

            for k in range(16):
                mel_k = mel_b[:, k]
                hub_k = hub_b[:, k]
                if k == 0:
                    pg = mg = pe = me = None
                else:
                    hs = 10 * k
                    gp_mu, _, _ = vae.encode_gesture(committed_6d[:, hs : hs + 20])
                    ep_mu, _, _ = vae.encode_expression(committed_exp[:, hs : hs + 20])
                    pg = torch.zeros(B, t_ges, vae.ges_latent_dim, device=device)
                    pg[:, :t_ges_pref] = (gp_mu - ges_mean) / ges_std
                    mg = torch.zeros(B, t_ges, 1, device=device)
                    mg[:, :t_ges_pref] = 1.0
                    pe = torch.zeros(B, 17, vae.exp_latent_dim, device=device)
                    pe[:, :10] = (ep_mu - exp_mean) / exp_std
                    me = torch.zeros(B, 17, 1, device=device)
                    me[:, :10] = 1.0

                with torch.cuda.amp.autocast(enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    zg, ze = matcher.sample(
                        model, (B, t_ges, vae.ges_latent_dim), (B, 17, vae.exp_latent_dim),
                        mel_k, hub_k, spk_b,
                        prefix_ges=pg, mask_ges=mg, prefix_exp=pe, mask_exp=me,
                        steps=steps, cfg_scale=cfg_scale, generator=gen,
                    )
                dec_6d = vae.decode_gesture(zg.float() * ges_std + ges_mean, target_len=34, pad=ges_pad)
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

            pred_aa[s_idx, b0:b1] = vae.flat_6d_to_axis_angle(committed_6d).cpu().numpy()
            pred_face[s_idx, b0:b1] = (committed_exp * face_std + face_mean).cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    fps = (len(SEEDS) * n_clips * 180.0) / max(elapsed, 1e-6)
    print(f"[Eval] {name:14s}: 52 clips x 2 seeds (18,720 frames) in {elapsed:6.1f}s ({fps:6.1f} FPS)")
    del model, vae
    torch.cuda.empty_cache()
    return pred_aa, pred_face, elapsed


@torch.no_grad()
def run_fm_e9_test52(
    ckpt_path: Path,
    data: Dict,
    device: torch.device,
    *,
    rk4_steps: int = 25,
    batch_size: int = 13,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run frozen raw-space FM E9 baseline across all 52 clips x 2 seeds."""
    ck = torch.load(ckpt_path, map_location=device)
    cfg = dict(ck["config"])
    cfg["fm_sample_steps"] = rk4_steps
    cfg["fm_solver"] = "rk4"
    cfg["fm_transition_blend"] = 0
    cfg["fm_rotation_speed_limit_deg"] = 0.0
    cfg["fm_rotation_smoothing_strength"] = 0.0
    opt = SimpleNamespace(**cfg)

    encoder = build_models(
        opt, opt.net_dim_pose,
        audio_dim=opt.audio_dim,
        audio_latent_dim=opt.audio_latent_dim,
        style_dim=opt.style_dim,
    ).to(device)
    encoder.load_state_dict(ck["encoder"], strict=True)
    encoder.eval()

    fm = FlowMatching(opt)
    aa_mean = data["aa_mean"]
    aa_std = data["aa_std"]
    face_mean = data["face_mean"]
    face_std = data["face_std"]

    n_clips = data["gt_aa"].shape[0]
    pred_aa = np.zeros((len(SEEDS), n_clips, 180, 141), dtype=np.float32)
    pred_face = np.zeros((len(SEEDS), n_clips, 180, 51), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()

    for s_idx, seed in enumerate(SEEDS):
        for b0 in range(0, n_clips, batch_size):
            b1 = min(b0 + batch_size, n_clips)
            B = b1 - b0
            torch.manual_seed(int(seed) + b0 * 97)
            torch.cuda.manual_seed_all(int(seed) + b0 * 97)

            mel_b = torch.from_numpy(data["mel"][b0:b1]).to(device)
            hub_b = torch.from_numpy(data["hubert"][b0:b1]).to(device, dtype=torch.float32)
            spk_idx = torch.from_numpy(data["speaker"][b0:b1]).to(device)
            style_b = torch.zeros(B, int(opt.style_dim), device=device)
            style_b.scatter_(1, spk_idx.unsqueeze(1), 1.0)

            committed = torch.zeros(B, 180, 192, device=device)
            len_b = torch.full((B,), 34, device=device, dtype=torch.long)
            for k in range(16):
                mk = {
                    "audio_emb": mel_b[:, k],
                    "length": len_b,
                    "person_id": style_b,
                    "add_cond": {"pretrain_aud_feat": hub_b[:, k]},
                    "pe_type": opt.PE,
                }
                if k == 0:
                    inpaint = None
                else:
                    hs = 10 * k
                    gt_ctx = torch.zeros(B, 34, 192, device=device)
                    gt_ctx[:, :20] = committed[:, hs : hs + 20]
                    mask = torch.zeros(B, 34, 192, dtype=torch.bool, device=device)
                    mask[:, :20] = True
                    inpaint = {"gt": gt_ctx, "outpainting_mask": mask}

                if inpaint is None:
                    out_k = fm.sample(
                        encoder, (B, 34, 192),
                        model_kwargs=mk,
                        progress=False,
                    )
                else:
                    out_k = fm.sample_with_inpaint(
                        encoder, (B, 34, 192),
                        model_kwargs=mk,
                        inpaint_dict=inpaint,
                        progress=False,
                    )
                out_k = out_k.float()
                if k == 0:
                    committed[:, :30] = out_k[:, :30]
                else:
                    c0 = 10 * k + 20
                    committed[:, c0 : c0 + 10] = out_k[:, 20:30]

            seq_np = committed.cpu().numpy()
            pred_aa[s_idx, b0:b1] = seq_np[..., :141] * aa_std + aa_mean
            pred_face[s_idx, b0:b1] = seq_np[..., 141:] * face_std + face_mean

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    fps = (len(SEEDS) * n_clips * 180.0) / max(elapsed, 1e-6)
    print(f"[Eval] {'FM_E9(rk4/25)':14s}: 52 clips x 2 seeds (18,720 frames) in {elapsed:6.1f}s ({fps:6.1f} FPS)")
    del encoder
    torch.cuda.empty_cache()
    return pred_aa, pred_face, elapsed


def judge_subset(name: str, pred_aa: np.ndarray, pred_face: np.ndarray, gt_aa: np.ndarray, gt_face: np.ndarray, fk: BeatUpperBodyFK) -> Dict:
    """Run exact identical 8-gate judge_candidate from auto_jitter_judge.py on any N-clip subset."""
    res = judge_candidate(name, pred_aa, pred_face, {"gt_aa": gt_aa, "gt_face": gt_face}, fk)
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    rep = evaluate_predictions(pred_aa, pred_face, gt_aa, gt_face)
    clean["n_clips"] = int(gt_aa.shape[0])
    clean["amp_gt"] = round(rep["full"]["arm"]["amp_gt_deg"], 2)
    return clean


def render_test52_sheet(report: Dict, out_path: Path) -> None:
    """Render 4-panel independent 52-clip Speech vs Conversation summary chart."""
    models = [r["name"] for r in report["all_52"]]
    colors = ["#d62728", "#1f77b4", "#9467bd", "#2ca02c", "#ff7f0e"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=160)

    # Panel 1: 48-Conversation Out-of-Domain Arm Velocity PSD
    ax = axes[0, 0]
    x = np.arange(3)
    w = 0.8 / max(len(models), 1)
    for i, r in enumerate(report["conv_48"]):
        p = r["arm_psd_vs_gt"]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, [p["low_0_2hz"], p["mid_2_4hz"], p["high_4_7.5hz"]], width=w * 0.92, color=colors[i % len(colors)], label=r["name"])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["0-2 Hz\n(Expressive)", "2-4 Hz\n(Strokes)", "4-7.5 Hz\n(Jitter/Tremor)"])
    ax.set_ylabel("Energy Ratio vs GT")
    ax.set_title("48 Unseen Conversations (Out-of-Domain): Arm Velocity Spectrum")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: 48-Conversation Jitter & Tremor Audit
    ax = axes[0, 1]
    x4 = np.arange(4)
    for i, r in enumerate(report["conv_48"]):
        vals = [r["arm_jerk_all_x"], r["arm_jerk_seam_x"], r["tremor_reversal_ratio"], r["upper_face_jerk_x"]]
        ax.bar(x4 + (i - (len(models) - 1) / 2) * w, vals, width=w * 0.92, color=colors[i % len(colors)], label=r["name"])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(x4)
    ax.set_xticklabels(["Arm Jerk\n(All)", "Arm Jerk\n(Seam)", "Reversal\nTremor", "Upper-Face\nJerk"])
    ax.set_ylabel("Ratio vs GT (<=1.0 = No Excess Jitter)")
    ax.set_title("48 Unseen Conversations: Multi-Axis Anti-Jitter Audit")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: 3D Wrist Spike Rate (> GT P95): Speech (4) vs Conversation (48)
    ax = axes[1, 0]
    xm = np.arange(len(models))
    sp_spk = [r["wrist_spike_rate_gt_p95"] * 100.0 for r in report["speech_4"]]
    cv_spk = [r["wrist_spike_rate_gt_p95"] * 100.0 for r in report["conv_48"]]
    ax.bar(xm - 0.18, sp_spk, width=0.34, color="#1f77b4", label="4 Unseen Speech")
    ax.bar(xm + 0.18, cv_spk, width=0.34, color="#ff7f0e", label="48 Unseen Conversations")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=1.0, label="GT Baseline (5%)")
    for i in range(len(models)):
        ax.text(i - 0.18, sp_spk[i] + 0.6, f"{sp_spk[i]:.1f}%", ha="center", fontsize=8)
        ax.text(i + 0.18, cv_spk[i] + 0.6, f"{cv_spk[i]:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(xm)
    ax.set_xticklabels(models, rotation=12, fontsize=9)
    ax.set_ylabel("Wrist Jerk Spike Rate (% frames > GT P95)")
    ax.set_title("3D World-Space Wrist Spike Rate: Speech vs Conversation Transfer")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 4: Composite Score & Arm Pose RMS on All 52 Test Clips
    ax = axes[1, 1]
    arm_v = [r["arm_rms_full"] for r in report["all_52"]]
    mouth_v = [r["mouth_mse"] * 1000.0 for r in report["all_52"]]
    ax.bar(xm - 0.18, arm_v, width=0.34, color="#2ca02c", label="Arm RMS (deg, lower better)")
    ax.bar(xm + 0.18, mouth_v, width=0.34, color="#9467bd", label="Mouth MSE x1000 (lower better)")
    for i, r in enumerate(report["all_52"]):
        ax.text(i, max(arm_v[i], mouth_v[i]) + 1.0, f"{r['gates_passed']}\nScore:{r['composite_score']:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xm)
    ax.set_xticklabels(models, rotation=12, fontsize=9)
    ax.set_ylabel("Error Magnitude (lower = better)")
    ax.set_title("All 52 Independent Test Clips (18,720 frames): Pose, Lip-Sync & Gates")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def print_layer_table(title: str, rows: List[Dict]) -> None:
    print(f"\n=== {title} ===")
    print(f"{'Model':14s} | {'Gates':>5s} | {'Score':>6s} | {'PCK':>6s} | {'Arm(l150)':>11s} | {'Fin':>5s} | {'Amp/GT':>11s} | {'PSD L/M/H':>14s} | {'Trem':>5s} | {'WSpk':>5s} | {'Sm/In':>5s} | {'Mouth':>8s} | {'UF_J':>5s}")
    print("-" * 138)
    for r in rows:
        p = r["arm_psd_vs_gt"]
        print(
            f"{r['name']:14s} | {r['gates_passed']:>5s} | {r['composite_score']:6.2f} | {r['pck_full']:5.2f}% | "
            f"{r['arm_rms_full']:5.2f}({r['arm_rms_later150']:5.2f}) | {r['fin_rms_full']:5.2f} | "
            f"{r['amp_full']:5.2f}/{r['amp_gt']:5.2f} | {p['low_0_2hz']:.2f}/{p['mid_2_4hz']:.2f}/{p['high_4_7.5hz']:.2f} | "
            f"{r['tremor_reversal_ratio']:4.2f}x | {r['wrist_spike_rate_gt_p95']*100:4.1f}% | "
            f"{r['seam_to_intra']:5.2f} | {r['mouth_mse']:8.6f} | {r['upper_face_jerk_x']:4.2f}x"
        )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_test52_dataset(device)
    fk = BeatUpperBodyFK()

    # Run all 5 frozen models once on all 52 independent test clips x 2 seeds
    preds = {}
    timings = {}

    e9_aa, e9_fc, e9_s = run_fm_e9_test52(
        Path("checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar"),
        data, device, rk4_steps=25, batch_size=13,
    )
    preds["FM_E9_rk25"] = (e9_aa, e9_fc)
    timings["FM_E9_rk25"] = round(e9_s, 2)

    lfm_specs = [
        ("LFM_v1_b4", Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v1/latent_fm_best.pt"), dict(steps=10, cfg_scale=1.0, blend=4)),
        ("LFM_v3c_b0", Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v3_clean/latent_fm_best.pt"), dict(steps=10, cfg_scale=1.0, blend=0)),
        ("LFM_v3c_c155", Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v3_clean/latent_fm_best.pt"), dict(steps=10, cfg_scale=1.55, blend=4)),
        ("LFM_v4d4_c135", Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v4_ds4/latent_fm_best.pt"), dict(steps=10, cfg_scale=1.35, blend=4)),
    ]
    for nm, vp, lp, kw in lfm_specs:
        aa, fc, sec = run_lfm_test52(nm, vp, lp, data, device, batch_size=13, **kw)
        preds[nm] = (aa, fc)
        timings[nm] = round(sec, 2)

    # Save compact predictions for reproducibility & optional visual export
    for nm, (aa, fc) in preds.items():
        np.save(OUT_DIR / f"pred_aa_{nm}.npy", aa.astype(np.float16))
        np.save(OUT_DIR / f"pred_face_{nm}.npy", fc.astype(np.float16))

    sp_idx = np.where(data["is_speech"])[0]
    cv_idx = np.where(~data["is_speech"])[0]
    assert len(sp_idx) == 4 and len(cv_idx) == 48

    report = {
        "protocol": "Frozen One-Shot Independent 52-Clip Test Evaluation (4 Speech + 48 Conversations, 2 seeds, 180 frames/clip = 18,720 frames/model)",
        "timings_seconds_18720f": timings,
        "speech_4": [],
        "conv_48": [],
        "all_52": [],
        "per_speaker_52": {},
    }

    for nm, (aa, fc) in preds.items():
        report["speech_4"].append(judge_subset(nm, aa[:, sp_idx], fc[:, sp_idx], data["gt_aa"][sp_idx], data["gt_face"][sp_idx], fk))
        report["conv_48"].append(judge_subset(nm, aa[:, cv_idx], fc[:, cv_idx], data["gt_aa"][cv_idx], data["gt_face"][cv_idx], fk))
        report["all_52"].append(judge_subset(nm, aa, fc, data["gt_aa"], data["gt_face"], fk))

    for spk_id, spk_name in SPEAKER_NAMES.items():
        sidx = np.where(data["speaker"] == spk_id)[0]
        report["per_speaker_52"][spk_name] = [
            judge_subset(nm, aa[:, sidx], fc[:, sidx], data["gt_aa"][sidx], data["gt_face"][sidx], fk)
            for nm, (aa, fc) in preds.items()
        ]

    print_layer_table("LAYER 1: 4 UNSEEN SPEECH CLIPS (prompt 9_9, 4 speakers x 2 seeds = 1,440 frames)", report["speech_4"])
    print_layer_table("LAYER 2: 48 UNSEEN CONVERSATION CLIPS (OUT-OF-DOMAIN, 48 x 2 seeds = 17,280 frames)", report["conv_48"])
    print_layer_table("LAYER 3: ALL 52 INDEPENDENT TEST CLIPS COMBINED (104 seqs = 18,720 frames)", report["all_52"])

    (OUT_DIR / "test52_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    render_test52_sheet(report, OUT_DIR / "test52_diagnostic_sheet.png")
    print(f"\nSaved complete 52-clip independent test report & diagnostic PNG to {OUT_DIR}")


if __name__ == "__main__":
    main()
