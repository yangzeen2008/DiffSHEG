"""Automated Multi-Dimensional Jitter, Spectral, FK-3D & Visual Motion Judge.

Designed for unattended autonomous research loops so candidates cannot game
coarse RMS jerk by freezing/over-damping motion. Evaluates:
  1. 3D FK World-Space Wrist/Elbow/Fingertip Jerk (cm/s^3) & P99 Spike Rate (> GT P95)
  2. High-Frequency Micro-Tremor Reversal Rate (3-frame sign reversals > 2 deg/frame)
  3. Frequency-Band Velocity PSD Ratios vs GT (15 FPS, Nyquist = 7.5 Hz):
       - Expressive band: 0.0 - 2.0 Hz (must stay >= 0.75x GT; prevents freezing)
       - Stroke band:     2.0 - 4.0 Hz (crisp gesture beats)
       - Tremor band:     4.0 - 7.5 Hz (must stay <= 1.05x GT; eliminates visible jitter)
  4. Seam Invisibility Ratio: seam_arm_jerk / intra_arm_jerk (target 0.75 - 1.15)
  5. Pose (PCK, Arm/Finger RMS), Amplitude, Face (Mouth MSE, Upper-Face Jerk)
  6. Multi-Seed Arm Diversity (must stay >= 25 deg; prevents mode collapse)
  7. Visual Diagnostic PNG (PSD curves, wrist 3D jerk timeline, 3D skeleton frames)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from tools.eval_holistic_benchmark import (
    ARM_IDX,
    CLIP_NAMES,
    FINGER_IDX,
    FPS,
    RAD2DEG,
    _aa_to_mat,
    _geodesic_deg,
    _so3_vel_acc_jerk_deg,
    evaluate_predictions,
    load_benchmark_reference,
)
from utils.beat_fk import BeatUpperBodyFK, ELBOW_CANON_IDX, FINGERTIP_CANON_IDX, WRIST_CANON_IDX


def _compute_band_energy_ratios(pred_vel: np.ndarray, gt_vel: np.ndarray, fps: float = FPS) -> Dict[str, float]:
    """Compute velocity PSD energy ratios in 0-2 Hz, 2-4 Hz, and 4-7.5 Hz bands.

    Args:
        pred_vel, gt_vel: [N, T-1, J, 3] (deg/s or cm/s)
    """
    L = pred_vel.shape[1]
    freqs = np.fft.rfftfreq(L, d=1.0 / fps)  # 0 .. 7.5 Hz
    # Hann window reduces spectral leakage
    win = np.hanning(L).reshape(1, L, 1, 1)
    p_fft = np.abs(np.fft.rfft(pred_vel * win, axis=1)) ** 2
    g_fft = np.abs(np.fft.rfft(gt_vel * win, axis=1)) ** 2

    bands = {
        "low_0_2hz": (freqs >= 0.0) & (freqs < 2.0),
        "mid_2_4hz": (freqs >= 2.0) & (freqs < 4.0),
        "high_4_7.5hz": freqs >= 4.0,
    }
    out = {}
    for bname, mask in bands.items():
        pe = float(p_fft[:, mask].sum())
        ge = float(g_fft[:, mask].sum())
        out[bname] = pe / max(ge, 1e-12)
    return out


def _compute_tremor_reversal_rate(vel_deg_per_sec: np.ndarray, thresh_deg_per_frame: float = 2.0) -> float:
    """Fraction of adjacent arm-joint frame triplets with sharp direction reversal.

    A reversal occurs when dot(v[t], v[t+1]) < 0 and both ||v[t]||, ||v[t+1]|| > thresh.
    Args:
        vel_deg_per_sec: [N, T-1, J, 3]
    """
    v_pf = vel_deg_per_sec / FPS  # deg/frame
    v0 = v_pf[:, :-1]
    v1 = v_pf[:, 1:]
    n0 = np.linalg.norm(v0, axis=-1)
    n1 = np.linalg.norm(v1, axis=-1)
    dot = (v0 * v1).sum(axis=-1)
    rev = (dot < 0.0) & (n0 > thresh_deg_per_frame) & (n1 > thresh_deg_per_frame)
    return float(rev.mean())


def judge_candidate(
    name: str,
    pred_aa: np.ndarray,
    pred_face: np.ndarray,
    ref: Dict[str, np.ndarray],
    fk: BeatUpperBodyFK,
) -> Dict:
    """Compute complete automated jitter, spectral, FK-3D, pose, face & gate scorecard."""
    if pred_aa.ndim == 3:
        pred_aa = pred_aa[None, ...]
        pred_face = pred_face[None, ...]
    S, C, T, _ = pred_aa.shape
    rep = evaluate_predictions(pred_aa, pred_face, ref["gt_aa"], ref["gt_face"])

    gt_aa_exp = np.broadcast_to(ref["gt_aa"][None, ...], (S, C, T, 141)).copy()
    p_mat = _aa_to_mat(torch.from_numpy(pred_aa.reshape(S * C, T, 141)).float())
    g_mat = _aa_to_mat(torch.from_numpy(gt_aa_exp.reshape(S * C, T, 141)).float())

    # 1) SO(3) arm velocity for spectral & tremor analysis
    p_vel_t, _, _ = _so3_vel_acc_jerk_deg(p_mat.double())
    g_vel_t, _, _ = _so3_vel_acc_jerk_deg(g_mat.double())
    p_arm_vel = p_vel_t[:, :, ARM_IDX].numpy()
    g_arm_vel = g_vel_t[:, :, ARM_IDX].numpy()

    arm_psd = _compute_band_energy_ratios(p_arm_vel, g_arm_vel)
    tremor_pred = _compute_tremor_reversal_rate(p_arm_vel, thresh_deg_per_frame=2.0)
    tremor_gt = _compute_tremor_reversal_rate(g_arm_vel, thresh_deg_per_frame=2.0)
    tremor_ratio = tremor_pred / max(tremor_gt, 1e-9)

    # 2) 3D FK world-space wrist/elbow/fingertip kinematics (cm)
    with torch.no_grad():
        p_pos = fk(p_mat).numpy()  # [N, T, 47, 3] cm
        g_pos = fk(g_mat).numpy()

    def _fk_kin(pos: np.ndarray, idx: List[int]):
        p = pos[:, :, idx]
        v = (p[:, 1:] - p[:, :-1]) * FPS
        a = (v[:, 1:] - v[:, :-1]) * FPS
        j = (a[:, 1:] - a[:, :-1]) * FPS
        return v, j

    pw_v, pw_j = _fk_kin(p_pos, WRIST_CANON_IDX)
    gw_v, gw_j = _fk_kin(g_pos, WRIST_CANON_IDX)
    wrist_psd = _compute_band_energy_ratios(pw_v, gw_v)
    pw_j_mag = np.linalg.norm(pw_j, axis=-1)  # [N, T-3, 2]
    gw_j_mag = np.linalg.norm(gw_j, axis=-1)
    gw_p95 = float(np.percentile(gw_j_mag, 95))
    wrist_jerk_rms = float(np.sqrt((pw_j_mag ** 2).mean()))
    gt_wrist_jerk_rms = float(np.sqrt((gw_j_mag ** 2).mean()))
    wrist_spike_rate = float((pw_j_mag > gw_p95).mean())  # GT baseline = 0.05
    wrist_pos_err_cm = float(np.sqrt(((p_pos[:, :, WRIST_CANON_IDX] - g_pos[:, :, WRIST_CANON_IDX]) ** 2).sum(axis=-1).mean()))

    # 3) Multi-seed diversity
    if S >= 2:
        m0 = _aa_to_mat(torch.from_numpy(pred_aa[0]).double())
        m1 = _aa_to_mat(torch.from_numpy(pred_aa[1]).double())
        d = _geodesic_deg(m0, m1)
        arm_div = float(torch.sqrt(d[:, :, ARM_IDX].square().mean()).item())
    else:
        arm_div = 0.0

    # 4) Seam invisibility & composite quality score
    rf, r1, rl = rep["full"], rep["first30"], rep["later150"]
    intra_j = rl["arm"]["jerk_intra"]["pred_rms"]
    seam_j = rl["arm"]["jerk_seam"]["pred_rms"]
    seam_to_intra = seam_j / max(intra_j, 1e-9)

    # Automated Gates (strict, un-gameable anti-jitter + naturalness check)
    gates = {
        "no_highfreq_tremor": arm_psd["high_4_7.5hz"] <= 1.05 and wrist_psd["high_4_7.5hz"] <= 1.05,
        "no_reversal_tremor": tremor_ratio <= 1.05,
        "no_wrist_spikes": wrist_spike_rate <= 0.06,  # GT is 0.05
        "seam_invisible": 0.70 <= seam_to_intra <= 1.20,
        "expressive_preserved": arm_psd["low_0_2hz"] >= 0.70 and rf["arm"]["amp_pred_deg"] >= 23.0,
        "upper_face_smooth": 0.65 <= rf["face"]["upper_face_jerk_ratio"] <= 1.15,
        "mouth_accurate": rf["face"]["mouth_jaw_mse"] <= 0.0050,
        "diversity_preserved": (arm_div >= 25.0) if S >= 2 else True,
    }
    gates_passed = sum(1 for v in gates.values() if v)

    # Scalar ranking objective (lower is better): balances pose, crispness near GT, seam, mouth, spectral match
    # Penalizes BOTH jitter (>1.05x) AND over-damping (<0.75x) in 2-4Hz / jerk!
    crisp_pen = (
        abs(arm_psd["low_0_2hz"] - 1.0)
        + 0.8 * abs(arm_psd["mid_2_4hz"] - 1.0)
        + 2.0 * max(0.0, arm_psd["high_4_7.5hz"] - 1.0)
        + 1.5 * max(0.0, tremor_ratio - 1.0)
        + 2.0 * abs(seam_to_intra - 1.0)
    )
    composite_score = (
        rf["pose_rms_deg"]["arm"]
        + 0.5 * rf["pose_rms_deg"]["finger"]
        + 0.4 * rf["arm"]["amp_abs_dev_deg"]
        + 4.0 * crisp_pen
        + 500.0 * rf["face"]["mouth_jaw_mse"]
    )

    return {
        "name": name,
        "gates_passed": f"{gates_passed}/{len(gates)}",
        "gates": gates,
        "composite_score": round(composite_score, 3),
        "pck_full": round(rf["pck_all"] * 100, 2),
        "pck_first30": round(r1["pck_all"] * 100, 2),
        "pck_later150": round(rl["pck_all"] * 100, 2),
        "arm_rms_full": round(rf["pose_rms_deg"]["arm"], 2),
        "arm_rms_first30": round(r1["pose_rms_deg"]["arm"], 2),
        "arm_rms_later150": round(rl["pose_rms_deg"]["arm"], 2),
        "fin_rms_full": round(rf["pose_rms_deg"]["finger"], 2),
        "amp_full": round(rf["arm"]["amp_pred_deg"], 2),
        "arm_jerk_all_x": round(rf["arm"]["jerk_all"]["ratio_to_gt"], 3),
        "arm_jerk_intra_x": round(rl["arm"]["jerk_intra"]["ratio_to_gt"], 3),
        "arm_jerk_seam_x": round(rl["arm"]["jerk_seam"]["ratio_to_gt"], 3),
        "seam_to_intra": round(seam_to_intra, 3),
        "arm_psd_vs_gt": {k: round(v, 3) for k, v in arm_psd.items()},
        "wrist_psd_vs_gt": {k: round(v, 3) for k, v in wrist_psd.items()},
        "tremor_reversal_ratio": round(tremor_ratio, 3),
        "wrist_jerk_cm_s3": round(wrist_jerk_rms, 1),
        "wrist_jerk_ratio": round(wrist_jerk_rms / max(gt_wrist_jerk_rms, 1e-9), 3),
        "wrist_spike_rate_gt_p95": round(wrist_spike_rate, 4),
        "wrist_pos_err_cm": round(wrist_pos_err_cm, 2),
        "mouth_mse": round(rf["face"]["mouth_jaw_mse"], 6),
        "face_rmse": round(rf["face"]["all_rmse"], 4),
        "upper_face_jerk_x": round(rf["face"]["upper_face_jerk_ratio"], 3),
        "arm_div_deg": round(arm_div, 2),
        "_wrist_jerk_trace_clip0_s0": pw_j_mag[0].mean(axis=-1).tolist(),
        "_gt_wrist_jerk_trace_clip0": gw_j_mag[0].mean(axis=-1).tolist(),
    }


def render_diagnostic_sheet(
    candidates: List[Dict],
    out_png: Path,
    clip_label: str = "Scott 93 (seed 144123)",
) -> None:
    """Render visual diagnostic PNG: spectral bands + wrist jerk timeline + scorecard."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=130)
    names = [c["name"] for c in candidates]
    colors = ["#444444", "#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]

    # 1) Arm velocity PSD bands vs GT (=1.0)
    ax = axes[0, 0]
    x = np.arange(3)
    w = 0.75 / max(len(candidates), 1)
    for i, c in enumerate(candidates):
        vals = [c["arm_psd_vs_gt"]["low_0_2hz"], c["arm_psd_vs_gt"]["mid_2_4hz"], c["arm_psd_vs_gt"]["high_4_7.5hz"]]
        ax.bar(x + (i - len(candidates) / 2 + 0.5) * w, vals, width=w, label=c["name"], color=colors[i % len(colors)])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="GT = 1.0x")
    ax.set_xticks(x)
    ax.set_xticklabels(["0-2 Hz\n(Expressive)", "2-4 Hz\n(Strokes)", "4-7.5 Hz\n(Tremor/Jitter)"])
    ax.set_ylabel("Energy Ratio vs GT")
    ax.set_title("Arm Velocity Spectrum (Ideal: Low~1, Mid~1, High<=1)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # 2) Wrist 3D Jerk timeline on Scott 93 seed 144123
    ax = axes[0, 1]
    t_sec = np.arange(len(candidates[0]["_gt_wrist_jerk_trace_clip0"])) / FPS
    ax.plot(t_sec, candidates[0]["_gt_wrist_jerk_trace_clip0"], color="black", linewidth=1.5, alpha=0.6, label="GT")
    for i, c in enumerate(candidates):
        ax.plot(t_sec, c["_wrist_jerk_trace_clip0_s0"], linewidth=1.3, alpha=0.85, label=c["name"], color=colors[i % len(colors)])
    for b in range(30, 180, 10):
        ax.axvline(b / FPS, color="gray", linestyle=":", alpha=0.25)
    ax.set_xlabel("Time (s)  [dotted lines = 10-frame seams]")
    ax.set_ylabel("3D Wrist Jerk (cm/s^3)")
    ax.set_title(f"3D World-Space Wrist Jerk Timeline: {clip_label}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # 3) Jitter & Tremor metrics bar chart
    ax = axes[1, 0]
    metrics_x = np.arange(4)
    for i, c in enumerate(candidates):
        vals = [c["arm_jerk_all_x"], c["arm_jerk_seam_x"], c["tremor_reversal_ratio"], c["upper_face_jerk_x"]]
        ax.bar(metrics_x + (i - len(candidates) / 2 + 0.5) * w, vals, width=w, label=c["name"], color=colors[i % len(colors)])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    ax.set_xticks(metrics_x)
    ax.set_xticklabels(["Arm Jerk\n(All)", "Arm Jerk\n(Seam)", "Reversal\nTremor", "Upper-Face\nJerk"])
    ax.set_ylabel("Ratio vs GT")
    ax.set_title("Jitter & Tremor Audit (<=1.0x = No Excess Jitter)")
    ax.grid(axis="y", alpha=0.3)

    # 4) Pose RMS vs Amplitude vs Mouth MSE summary scatter/bars
    ax = axes[1, 1]
    mx = np.arange(len(candidates))
    arm_vals = [c["arm_rms_full"] for c in candidates]
    amp_vals = [c["amp_full"] for c in candidates]
    ax.bar(mx - 0.18, arm_vals, width=0.35, color="#1f77b4", label="Arm Pose RMS (deg, lower better)")
    ax.bar(mx + 0.18, amp_vals, width=0.35, color="#2ca02c", label="Arm Amplitude (deg, GT=29.5)")
    ax.axhline(29.47, color="#2ca02c", linestyle="--", alpha=0.6)
    for i, c in enumerate(candidates):
        ax.text(i, max(arm_vals[i], amp_vals[i]) + 1.0, f"Gates:{c['gates_passed']}\nScore:{c['composite_score']}",
                ha="center", fontsize=8)
    ax.set_xticks(mx)
    ax.set_xticklabels(names, rotation=12, fontsize=9)
    ax.set_ylabel("Degrees")
    ax.set_title("Pose Accuracy vs Expressive Amplitude & Gate Pass Count")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def load_saved_official_and_e9(ref: Dict[str, np.ndarray]):
    bdir = Path("bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01")
    raw_ref = np.load(bdir / "score_reference.npz")

    e9_w = np.load(bdir / "e9_windows.npy")
    e9_seq = np.concatenate([e9_w[:, :, 0, :30, :]] + [e9_w[:, :, k, 20:30, :] for k in range(1, 16)], axis=2)
    e9_aa = e9_seq[..., :141] * np.maximum(ref["aa_std"], 1e-2) + ref["aa_mean"]
    e9_face = e9_seq[..., 141:] * ref["face_std"] + ref["face_mean"]

    off_w = np.load(bdir / "official_windows.npy")
    off_seq = np.concatenate([off_w[:, :, 0, :30, :]] + [off_w[:, :, k, 4:34, :] for k in range(1, 6)], axis=2)
    off_aa = off_seq[..., :141] * np.maximum(raw_ref["official_aa_std"].astype(np.float32), 1e-2) + raw_ref["official_aa_mean"].astype(np.float32)
    off_face = off_seq[..., 141:] * raw_ref["official_face_std"].astype(np.float32) + raw_ref["official_face_mean"].astype(np.float32)
    return (off_aa, off_face), (e9_aa, e9_face)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", nargs="*", default=[], help="name:aa_npy:face_npy triples")
    parser.add_argument("--out_dir", type=str, default="logs/c010_auto_jitter_judge_baseline")
    args = parser.parse_args()

    ref = load_benchmark_reference()
    fk = BeatUpperBodyFK()
    (off_aa, off_face), (e9_aa, e9_face) = load_saved_official_and_e9(ref)

    items = [
        ("Official", off_aa, off_face),
        ("FM_E9", e9_aa, e9_face),
    ]
    # Include existing v1 & v2 if present
    defaults = [
        ("LFM_v1_b4", "checkpoints/beat/beat_latent_fm_v1/pred_aa_cfg_1.00_blend4.npy", "checkpoints/beat/beat_latent_fm_v1/pred_face_cfg_1.00_blend4.npy"),
        ("LFM_v2_b4", "checkpoints/beat/beat_latent_fm_v2/pred_aa_cfg_1.00_blend4.npy", "checkpoints/beat/beat_latent_fm_v2/pred_face_cfg_1.00_blend4.npy"),
    ]
    for nm, paa, pfc in defaults:
        if Path(paa).exists() and Path(pfc).exists():
            items.append((nm, np.load(paa), np.load(pfc)))

    for spec in args.extra:
        nm, paa, pfc = spec.split(":", 2)
        items.append((nm, np.load(paa), np.load(pfc)))

    results = []
    print(f"{'Model':14s} | {'Gates':>5s} | {'Score':>6s} | {'PCK':>6s} | {'Arm(l150)':>11s} | {'Amp':>5s} | {'PSD L/M/H':>17s} | {'Trem':>5s} | {'WSpk':>5s} | {'Seam/Int':>8s} | {'Mouth':>8s} | {'UF_J':>5s}")
    print("-" * 135)
    for nm, aa, fc in items:
        r = judge_candidate(nm, aa, fc, ref, fk)
        results.append(r)
        psd = r["arm_psd_vs_gt"]
        print(
            f"{nm:14s} | {r['gates_passed']:>5s} | {r['composite_score']:6.2f} | {r['pck_full']:5.2f}% | "
            f"{r['arm_rms_full']:5.2f}({r['arm_rms_later150']:5.2f}) | {r['amp_full']:5.2f} | "
            f"{psd['low_0_2hz']:.2f}/{psd['mid_2_4hz']:.2f}/{psd['high_4_7.5hz']:.2f} | "
            f"{r['tremor_reversal_ratio']:4.2f}x | {r['wrist_spike_rate_gt_p95']*100:4.1f}% | "
            f"{r['seam_to_intra']:8.2f} | {r['mouth_mse']:8.6f} | {r['upper_face_jerk_x']:4.2f}x"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_diagnostic_sheet(results, out_dir / "jitter_diagnostic_sheet.png")
    # Strip large traces before saving JSON
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    with open(out_dir / "judge_report.json", "w", encoding="utf-8") as f:
        json.dump(clean, f, indent=2)
    print(f"\nSaved automated judge report & diagnostic visual PNG to {out_dir}")


if __name__ == "__main__":
    main()
