"""60-Second (900-Frame, 87 Warm Windows) Ultra-Long Autoregressive Rollout Stress Test.

Strictly uses 4 balanced OPEN VALIDATION recordings (Prompt 0_8_8, 73-102s each, all 4 speakers):
  - 1_wayne_0_8_8   (73.0s)
  - 2_scott_0_8_8   (78.0s)
  - 3_solomon_0_8_8 (86.0s)
  - 4_lawrence_0_8_8(102.0s)
Zero touch on the 52-clip test split or unseen speaker 10_kieks.

Evaluates 5 consecutive 12-second (180-frame) segments (0-12s, 12-24s, 24-36s, 36-48s, 48-60s)
to test whether autoregressive self-history rollout suffers drift, amplitude collapse/freeze,
jitter accumulation, or seam blow-up across 87 consecutive warm windows (7,200 frames/model).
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
from preprocess_beat import RAW_DIR, _read_bvh_motion, _target_times, resample_facial_json
from runner import build_models
from tools.auto_jitter_judge import judge_candidate
from tools.eval_holistic_benchmark import ARM_IDX, evaluate_predictions
from tools.train_latent_fm import load_vae
from utils.audio_conditioning import build_legacy_windowed_conditions, load_audio_16k
from utils.beat_fk import BeatUpperBodyFK

CACHE_ROOT = Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train")
OUT_DIR = Path("logs/c010_long_rollout_60s")
SEEDS = (144123, 244123)
N_FRAMES = 900          # 60.0s @ 15 FPS
N_WINDOWS = 88          # 1 cold (30f) + 87 warm (10f each) = 900f
START_FRAME = 100
CLIPS = [
    ("1", 0, "Wayne", "1_wayne_0_8_8"),
    ("2", 1, "Scott", "2_scott_0_8_8"),
    ("3", 2, "Solomon", "3_solomon_0_8_8"),
    ("4", 3, "Lawrence", "4_lawrence_0_8_8"),
]


def prepare_60s_val_data(device: torch.device) -> Dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_DIR / "val60s_conditions_and_gt.npz"

    aa_mean = np.load(CACHE_ROOT / "axis_angle_mean.npy").astype(np.float32)
    aa_std = np.maximum(np.load(CACHE_ROOT / "axis_angle_std.npy").astype(np.float32), 1e-2)
    face_mean = np.load(CACHE_ROOT / "facial52" / "json_mean.npy").astype(np.float32)
    face_std = np.load(CACHE_ROOT / "facial52" / "json_std.npy").astype(np.float32)

    if cache_path.exists():
        print(f"[Data] Loading cached 60s val stress-test data from {cache_path}")
        d = np.load(cache_path)
        return {
            "gt_aa": d["gt_aa"],
            "gt_face": d["gt_face"],
            "mel": d["mel"],
            "hubert": d["hubert"],
            "speaker": d["speaker"],
            "aa_mean": aa_mean,
            "aa_std": aa_std,
            "face_mean": face_mean,
            "face_std": face_std,
        }

    print("[Data] Extracting 60s (900-frame, 88-window) Mel + HuBERT + GT for 4 val clips...")
    t0 = time.time()
    processor = AutoFeatureExtractor.from_pretrained("facebook/hubert-large-ls960-ft", local_files_only=True)
    hubert_model = HubertModel.from_pretrained("facebook/hubert-large-ls960-ft", local_files_only=True).to(device).eval()

    n = len(CLIPS)
    gt_aa = np.zeros((n, N_FRAMES, 141), dtype=np.float32)
    gt_face = np.zeros((n, N_FRAMES, 51), dtype=np.float32)
    mel_all = np.zeros((n, N_WINDOWS, 34, 128), dtype=np.float32)
    hub_all = np.zeros((n, N_WINDOWS, 34, 1024), dtype=np.float16)
    spk_all = np.zeros((n,), dtype=np.int64)

    src_frames = [START_FRAME + 10 * k for k in range(N_WINDOWS)]

    for i, (sid_str, spk_id, spk_name, stem) in enumerate(CLIPS):
        bvh_p = Path(RAW_DIR) / sid_str / f"{stem}.bvh"
        wav_p = bvh_p.with_suffix(".wav")
        jsn_p = bvh_p.with_suffix(".json")

        motion, src_fps = _read_bvh_motion(str(bvh_p))
        n_bvh_15 = int(round((motion.shape[0] / src_fps) * 15.0))
        audio_16k = load_audio_16k(str(wav_p), 16000)
        n_aud_15 = int(audio_16k.size * 15 // 16000)
        face_out, _ = resample_facial_json(str(jsn_p), 15.0, min(n_bvh_15, n_aud_15))
        n_avail = min(n_bvh_15, n_aud_15, len(face_out["frames"]))
        assert START_FRAME + N_FRAMES + 4 <= n_avail, f"{stem} too short: {n_avail}"

        times = _target_times(n_avail, 15.0)
        idx = np.clip(np.rint(times * src_fps).astype(np.int64), 0, motion.shape[0] - 1)
        euler_deg = motion[idx][START_FRAME : START_FRAME + N_FRAMES].reshape(N_FRAMES, 47, 3)
        mats = rot_cvt.euler_angles_to_matrix(torch.from_numpy(np.deg2rad(euler_deg)), "XYZ")
        gt_aa[i] = rot_cvt.matrix_to_axis_angle(mats).numpy().reshape(N_FRAMES, 141).astype(np.float32)
        face_arr = np.asarray([f["weights"] for f in face_out["frames"]], dtype=np.float32)
        gt_face[i] = face_arr[START_FRAME : START_FRAME + N_FRAMES]

        conds = build_legacy_windowed_conditions(
            audio_16k, src_frames, processor=processor, model=hubert_model,
            device=device, batch_size=22, tail_padding="zero",
        )
        mel_all[i] = conds["mel"].astype(np.float32)
        hub_all[i] = conds["hubert"].cpu().numpy().astype(np.float16)
        spk_all[i] = spk_id
        print(f"  Prepared {stem} ({n_avail}f avail, {time.time()-t0:.1f}s)")

    del hubert_model, processor
    torch.cuda.empty_cache()

    np.savez_compressed(
        cache_path, gt_aa=gt_aa, gt_face=gt_face, mel=mel_all, hubert=hub_all, speaker=spk_all,
    )
    return {
        "gt_aa": gt_aa, "gt_face": gt_face, "mel": mel_all, "hubert": hub_all, "speaker": spk_all,
        "aa_mean": aa_mean, "aa_std": aa_std, "face_mean": face_mean, "face_std": face_std,
    }


@torch.no_grad()
def run_lfm_60s(
    name: str, vae_ckpt: Path, lfm_ckpt: Path, data: Dict, device: torch.device,
    *, steps: int = 10, cfg_scale: float = 1.0, blend: int = 4,
) -> Tuple[np.ndarray, np.ndarray, float]:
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
        ges_adaln_smooth=bool(largs.get("ges_adaln_smooth", False)),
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

    B = data["gt_aa"].shape[0]
    mel_b = torch.from_numpy(data["mel"]).to(device)
    hub_b = torch.from_numpy(data["hubert"]).to(device, dtype=torch.float32)
    spk_b = torch.from_numpy(data["speaker"]).to(device)

    pred_aa = np.zeros((len(SEEDS), B, N_FRAMES, 141), dtype=np.float32)
    pred_face = np.zeros((len(SEEDS), B, N_FRAMES, 51), dtype=np.float32)

    torch.cuda.synchronize()
    t0 = time.time()
    for s_idx, seed in enumerate(SEEDS):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        committed_6d = torch.zeros(B, N_FRAMES, 47 * 6, device=device)
        committed_exp = torch.zeros(B, N_FRAMES, 51, device=device)
        prev_la_6d = None
        prev_la_exp = None

        for k in range(N_WINDOWS):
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

            with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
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

        pred_aa[s_idx] = vae.flat_6d_to_axis_angle(committed_6d).cpu().numpy()
        pred_face[s_idx] = (committed_exp * face_std + face_mean).cpu().numpy()

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    fps = (len(SEEDS) * B * N_FRAMES) / max(elapsed, 1e-6)
    print(f"[60s Rollout] {name:18s}: 4 clips x 60s x 2 seeds (7,200f) in {elapsed:5.1f}s ({fps:6.1f} FPS)")
    del model, vae
    torch.cuda.empty_cache()
    return pred_aa, pred_face, elapsed


@torch.no_grad()
def run_fm_e9_60s(ckpt_path: Path, data: Dict, device: torch.device, rk4_steps: int = 25) -> Tuple[np.ndarray, np.ndarray, float]:
    ck = torch.load(ckpt_path, map_location=device)
    cfg = dict(ck["config"])
    cfg["fm_sample_steps"] = rk4_steps
    cfg["fm_solver"] = "rk4"
    cfg["fm_transition_blend"] = 0
    cfg["fm_rotation_speed_limit_deg"] = 0.0
    cfg["fm_rotation_smoothing_strength"] = 0.0
    opt = SimpleNamespace(**cfg)

    encoder = build_models(
        opt, opt.net_dim_pose, audio_dim=opt.audio_dim,
        audio_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
    ).to(device)
    encoder.load_state_dict(ck["encoder"], strict=True)
    encoder.eval()
    fm = FlowMatching(opt)

    B = data["gt_aa"].shape[0]
    mel_b = torch.from_numpy(data["mel"]).to(device)
    hub_b = torch.from_numpy(data["hubert"]).to(device, dtype=torch.float32)
    spk_idx = torch.from_numpy(data["speaker"]).to(device)
    style_b = torch.zeros(B, int(opt.style_dim), device=device)
    style_b.scatter_(1, spk_idx.unsqueeze(1), 1.0)
    len_b = torch.full((B,), 34, device=device, dtype=torch.long)

    pred_aa = np.zeros((len(SEEDS), B, N_FRAMES, 141), dtype=np.float32)
    pred_face = np.zeros((len(SEEDS), B, N_FRAMES, 51), dtype=np.float32)

    torch.cuda.synchronize()
    t0 = time.time()
    for s_idx, seed in enumerate(SEEDS):
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        committed = torch.zeros(B, N_FRAMES, 192, device=device)
        for k in range(N_WINDOWS):
            mk = {
                "audio_emb": mel_b[:, k],
                "length": len_b,
                "person_id": style_b,
                "add_cond": {"pretrain_aud_feat": hub_b[:, k]},
                "pe_type": opt.PE,
            }
            if k == 0:
                out_k = fm.sample(encoder, (B, 34, 192), model_kwargs=mk, progress=False).float()
                committed[:, :30] = out_k[:, :30]
            else:
                hs = 10 * k
                gt_ctx = torch.zeros(B, 34, 192, device=device)
                gt_ctx[:, :20] = committed[:, hs : hs + 20]
                mask = torch.zeros(B, 34, 192, dtype=torch.bool, device=device)
                mask[:, :20] = True
                out_k = fm.sample_with_inpaint(
                    encoder, (B, 34, 192), model_kwargs=mk,
                    inpaint_dict={"gt": gt_ctx, "outpainting_mask": mask}, progress=False,
                ).float()
                c0 = 10 * k + 20
                committed[:, c0 : c0 + 10] = out_k[:, 20:30]

        seq_np = committed.cpu().numpy()
        pred_aa[s_idx] = seq_np[..., :141] * data["aa_std"] + data["aa_mean"]
        pred_face[s_idx] = seq_np[..., 141:] * data["face_std"] + data["face_mean"]

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    fps = (len(SEEDS) * B * N_FRAMES) / max(elapsed, 1e-6)
    print(f"[60s Rollout] {'FM_E9_rk25':18s}: 4 clips x 60s x 2 seeds (7,200f) in {elapsed:5.1f}s ({fps:6.1f} FPS)")
    del encoder
    torch.cuda.empty_cache()
    return pred_aa, pred_face, elapsed


def compute_max_seam_jump_deg(pred_aa: np.ndarray) -> Tuple[float, float]:
    """Compute P95 and Max single-frame arm rotation jump across all 87 warm seams (t=30,40,...,890)."""
    # pred_aa: [S, B, 900, 141] -> [S, B, 900, 47, 3]
    aa = pred_aa.reshape(*pred_aa.shape[:3], 47, 3)[..., ARM_IDX, :]
    # Fast geodesic delta norm approx / exact via rotation matrices at seam frames
    seam_idx = np.arange(30, N_FRAMES, 10)  # 87 seams
    prev_aa = torch.from_numpy(aa[:, :, seam_idx - 1, :, :])
    curr_aa = torch.from_numpy(aa[:, :, seam_idx, :, :])
    r_prev = rot_cvt.axis_angle_to_matrix(prev_aa)
    r_curr = rot_cvt.axis_angle_to_matrix(curr_aa)
    r_rel = torch.matmul(r_prev.transpose(-1, -2), r_curr)
    tr = r_rel[..., 0, 0] + r_rel[..., 1, 1] + r_rel[..., 2, 2]
    ang_deg = torch.rad2deg(torch.acos(torch.clamp((tr - 1.0) * 0.5, -1.0, 1.0))).numpy()  # [S,B,87,8]
    per_seam_rms = np.sqrt(np.mean(ang_deg ** 2, axis=-1))  # [S, B, 87]
    return float(np.percentile(per_seam_rms, 95)), float(np.max(per_seam_rms))


def analyze_60s(name: str, pred_aa: np.ndarray, pred_face: np.ndarray, gt_aa: np.ndarray, gt_face: np.ndarray, fk: BeatUpperBodyFK) -> Dict:
    """Evaluate 5 consecutive 12-second (180-frame) bins + full 60s summary + worst seam."""
    bins = []
    for b_idx in range(5):
        f0, f1 = b_idx * 180, (b_idx + 1) * 180
        gt_amp = evaluate_predictions(gt_aa[None, :, f0:f1], gt_face[None, :, f0:f1], gt_aa[:, f0:f1], gt_face[:, f0:f1])["full"]["arm"]["amp_gt_deg"]
        res = judge_candidate(
            f"{name}_b{b_idx}",
            pred_aa[:, :, f0:f1], pred_face[:, :, f0:f1],
            {"gt_aa": gt_aa[:, f0:f1], "gt_face": gt_face[:, f0:f1]}, fk,
        )
        bins.append({
            "window": f"{b_idx*12}-{(b_idx+1)*12}s",
            "score": round(res["composite_score"], 2),
            "arm_rms": round(res["arm_rms_full"], 2),
            "amp_pred": round(res["amp_full"], 2),
            "amp_gt": round(float(gt_amp), 2),
            "amp_pct": round(100.0 * res["amp_full"] / max(float(gt_amp), 1e-4), 1),
            "psd_high": round(res["arm_psd_vs_gt"]["high_4_7.5hz"], 3),
            "tremor": round(res["tremor_reversal_ratio"], 3),
            "wrist_spike_pct": round(res["wrist_spike_rate_gt_p95"] * 100.0, 2),
            "seam_intra": round(res["seam_to_intra"], 3),
            "mouth_mse": round(res["mouth_mse"], 6),
        })

    seam_p95, seam_max = compute_max_seam_jump_deg(pred_aa)
    # Drift = last 12s (48-60s) minus first 12s (0-12s)
    return {
        "bins": bins,
        "mean_score": round(float(np.mean([b["score"] for b in bins])), 2),
        "mean_arm_rms": round(float(np.mean([b["arm_rms"] for b in bins])), 2),
        "mean_amp_pct": round(float(np.mean([b["amp_pct"] for b in bins])), 1),
        "mean_psd_high": round(float(np.mean([b["psd_high"] for b in bins])), 3),
        "mean_tremor": round(float(np.mean([b["tremor"] for b in bins])), 3),
        "mean_wrist_spike_pct": round(float(np.mean([b["wrist_spike_pct"] for b in bins])), 2),
        "mean_seam_intra": round(float(np.mean([b["seam_intra"] for b in bins])), 3),
        "mean_mouth_mse": round(float(np.mean([b["mouth_mse"] for b in bins])), 6),
        "seam_jump_p95_deg": round(seam_p95, 2),
        "seam_jump_max_deg": round(seam_max, 2),
        "drift_arm_rms_end_minus_start": round(bins[-1]["arm_rms"] - bins[0]["arm_rms"], 2),
        "drift_amp_pct_end_minus_start": round(bins[-1]["amp_pct"] - bins[0]["amp_pct"], 1),
        "drift_wspk_end_minus_start": round(bins[-1]["wrist_spike_pct"] - bins[0]["wrist_spike_pct"], 2),
    }


def plot_drift(report: Dict, out_png: Path) -> None:
    x_labels = ["0-12s", "12-24s", "24-36s", "36-48s", "48-60s"]
    x = np.arange(5)
    palette = {
        "FM_E9_rk25": ("#d62728", "--", "o"),
        "LFM_v1_b4": ("#1f77b4", "-", "s"),
        "LFM_v3c_c155": ("#00a6fb", "-", "^"),
        "LFM_v4d4_c135": ("#2ca02c", "-", "D"),
        "LFM_v5_c135": ("#9467bd", "-", "P"),
        "LFM_v5_c155": ("#ff7f0e", "-", "*"),
    }
    specs = [
        ("wrist_spike_pct", "3D Wrist Jerk Spikes (%) ↓", None),
        ("psd_high", "High-Freq 4-7.5 Hz Jitter (× GT) ↓", 1.0),
        ("tremor", "3-Frame Reversal Tremor (× GT) ↓", 1.0),
        ("amp_pct", "Arm Amplitude Retention (% GT) → 100%", 100.0),
        ("arm_rms", "Arm Pose RMS Error (deg) ↓", None),
        ("mouth_mse", "Mouth/Jaw MSE ↓", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), dpi=150)
    for ax, (key, title, ref_line) in zip(axes.flat, specs):
        for name, r in report["models"].items():
            color, ls, mk = palette.get(name, ("#555555", "-", "o"))
            ys = [b[key] for b in r["bins"]]
            ax.plot(x, ys, label=name, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=6)
        if ref_line is not None:
            ax.axhline(ref_line, color="#888888", linestyle=":", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(alpha=0.28)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("60-Second (900-Frame, 87 Warm Windows) Ultra-Long Rollout Drift Analysis (4 Val Speakers × 2 Seeds)",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=min(6, len(labels)), fontsize=10, frameon=True)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out_png)
    plt.close(fig)
    print(f"[Plot] Saved drift chart to {out_png}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_60s_val_data(device)
    fk = BeatUpperBodyFK()

    candidates = [
        ("FM_E9_rk25", "e9", Path("checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar"), None, 1.0, 0),
        ("LFM_v1_b4", "lfm", Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v1/latent_fm_best.pt"), 1.0, 4),
        ("LFM_v3c_c155", "lfm", Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v3_clean/latent_fm_best.pt"), 1.55, 4),
        ("LFM_v4d4_c135", "lfm", Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), Path("checkpoints/beat/beat_latent_fm_v4_ds4/latent_fm_best.pt"), 1.35, 4),
    ]
    v5_ckpt = Path("checkpoints/beat/beat_latent_fm_v5_ds2_smooth/latent_fm_best.pt")
    if v5_ckpt.exists():
        candidates.append(("LFM_v5_c135", "lfm", Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt"), v5_ckpt, 1.35, 4))
        candidates.append(("LFM_v5_c155", "lfm", Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt"), v5_ckpt, 1.55, 4))

    report = {"n_frames": N_FRAMES, "n_windows": N_WINDOWS, "n_warm_seams": N_WINDOWS - 1, "clips": [c[3] for c in CLIPS], "models": {}}

    for name, kind, p1, p2, cfg, blend in candidates:
        if kind == "e9":
            paa, pface, sec = run_fm_e9_60s(p1, data, device, rk4_steps=25)
        else:
            paa, pface, sec = run_lfm_60s(name, p1, p2, data, device, steps=10, cfg_scale=cfg, blend=blend)
        an = analyze_60s(name, paa, pface, data["gt_aa"], data["gt_face"], fk)
        an["runtime_sec"] = round(sec, 2)
        an["fps"] = round((len(SEEDS) * len(CLIPS) * N_FRAMES) / max(sec, 1e-6), 1)
        report["models"][name] = an

    out_json = OUT_DIR / "long_rollout_60s_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_drift(report, OUT_DIR / "long_rollout_60s_drift.png")

    print("\n=== 60-SECOND (900-FRAME, 87 WARM SEAMS) ULTRA-LONG ROLLOUT SUMMARY ===")
    hdr = f"{'Model':15s} | {'FPS':6s} | {'Score':5s} | {'Arm':5s} | {'Amp%':5s} | {'4-7.5H':6s} | {'Trem':5s} | {'WSpk%':5s} | {'S/I':4s} | {'MaxSeam':7s} | {'Drift(Amp%/WSpk)':16s}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in report["models"].items():
        print(
            f"{name:15s} | {r['fps']:6.1f} | {r['mean_score']:5.2f} | {r['mean_arm_rms']:5.2f} | "
            f"{r['mean_amp_pct']:5.1f} | {r['mean_psd_high']:6.3f} | {r['mean_tremor']:5.3f} | "
            f"{r['mean_wrist_spike_pct']:5.2f} | {r['mean_seam_intra']:4.2f} | "
            f"{r['seam_jump_p95_deg']:3.1f}/{r['seam_jump_max_deg']:3.1f} | "
            f"{r['drift_amp_pct_end_minus_start']:+5.1f}% / {r['drift_wspk_end_minus_start']:+5.2f}%"
        )
    print(f"\nSaved JSON report to {out_json}")


if __name__ == "__main__":
    main()
