"""Shared holistic benchmark evaluator aligned with official_e9_rolling_val_v2_run01.

Evaluates 180-frame sequences on the 4 open validation recordings
(Scott 93, Scott 92, Lawrence 94, Lawrence 90, 15 FPS) using SO(3) geodesic
pose error, velocity/jerk dynamics (within-window & seam), 30-frame block
amplitude, and 51-channel facial metrics.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

import datasets.rotation_converter as rot_cvt
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS

FPS = 15.0
RAD2DEG = 180.0 / math.pi

TORSO_IDX = [0, 1, 2]
ARM_IDX = [3, 4, 5, 6, 25, 26, 27, 28]
RIGHT_FINGER_IDX = list(range(7, 25))
LEFT_FINGER_IDX = list(range(29, 47))
FINGER_IDX = RIGHT_FINGER_IDX + LEFT_FINGER_IDX
ALL_IDX = list(range(47))

# Standard BEAT 51-dim ARKit blendshape grouping matching DiffSHEG benchmark
MOUTH_JAW_IDX = list(range(22, 49))
UPPER_FACE_IDX = [i for i in range(51) if i not in MOUTH_JAW_IDX]

BENCHMARK_DIR = Path("bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01")
CLIP_NAMES = ["2_scott_0_93_93", "2_scott_0_92_92", "4_lawrence_0_94_94", "4_lawrence_0_90_90"]


def load_benchmark_reference(benchmark_dir: Path = BENCHMARK_DIR) -> Dict[str, np.ndarray]:
    ref = np.load(benchmark_dir / "score_reference.npz")
    cond = np.load(benchmark_dir / "conditions.npz")
    return {
        "gt_aa": ref["aa"].astype(np.float32),          # [4, 180, 141] raw axis-angle (rad)
        "gt_face": ref["face"].astype(np.float32),      # [4, 180, 51] raw blendshapes
        "aa_mean": ref["e9_aa_mean"].astype(np.float32),
        "aa_std": ref["e9_aa_std"].astype(np.float32),
        "face_mean": ref["e9_face_mean"].astype(np.float32),
        "face_std": ref["e9_face_std"].astype(np.float32),
        "mel": cond["mel"].astype(np.float32),          # [4, 16, 34, 128]
        "hubert": cond["hubert"].astype(np.float32),    # [4, 16, 34, 1024]
        "speaker": cond["speaker"].astype(np.int64),    # [4]
    }


def _aa_to_mat(aa: torch.Tensor) -> torch.Tensor:
    # aa: [..., 141] -> [..., 47, 3, 3]
    shape = aa.shape[:-1]
    return rot_cvt.axis_angle_to_matrix(aa.reshape(*shape, 47, 3))


def _geodesic_deg(mat_a: torch.Tensor, mat_b: torch.Tensor) -> torch.Tensor:
    rel = mat_a.transpose(-1, -2) @ mat_b
    vec = rot_cvt.matrix_to_axis_angle(rel)
    return torch.linalg.vector_norm(vec, dim=-1) * RAD2DEG


def _so3_vel_acc_jerk_deg(mats: torch.Tensor, fps: float = FPS):
    """mats: [N, T, J, 3, 3] -> vel(deg/s), acc(deg/s^2), jerk(deg/s^3) vector norms & vectors."""
    rel = mats[:, :-1].transpose(-1, -2) @ mats[:, 1:]
    vel_vec = rot_cvt.matrix_to_axis_angle(rel) * (RAD2DEG * fps)     # [N, T-1, J, 3]
    acc_vec = (vel_vec[:, 1:] - vel_vec[:, :-1]) * fps                # [N, T-2, J, 3]
    jerk_vec = (acc_vec[:, 1:] - acc_vec[:, :-1]) * fps               # [N, T-3, J, 3]
    return vel_vec, acc_vec, jerk_vec


def _block_amplitude_deg(mats: torch.Tensor, joint_idx: List[int], block_len: int = 30) -> torch.Tensor:
    """RMS angular displacement relative to each 30-frame block's first frame."""
    N, T = mats.shape[:2]
    m = mats[:, :, joint_idx]  # [N, T, J, 3, 3]
    n_blocks = T // block_len
    if n_blocks == 0:
        anchor = m[:, :1]
        disp = _geodesic_deg(anchor.expand_as(m), m)
        return disp
    blocks = m[:, : n_blocks * block_len].reshape(N, n_blocks, block_len, len(joint_idx), 3, 3)
    anchors = blocks[:, :, :1].expand_as(blocks)
    disp = _geodesic_deg(anchors, blocks)  # [N, n_blocks, block_len, J]
    return disp


def evaluate_predictions(
    pred_aa: np.ndarray,
    pred_face: np.ndarray,
    gt_aa: np.ndarray,
    gt_face: np.ndarray,
    seam_stride: int = 10,
    first_window_len: int = 30,
) -> Dict[str, Dict]:
    """Evaluate predictions against GT on full / first30 / later150 stages.

    Args:
        pred_aa:   [S, 4, 180, 141] or [4, 180, 141] raw axis-angle (rad)
        pred_face: [S, 4, 180, 51]  or [4, 180, 51]  raw blendshapes
        gt_aa:     [4, 180, 141] raw axis-angle (rad)
        gt_face:   [4, 180, 51]  raw blendshapes
    """
    if pred_aa.ndim == 3:
        pred_aa = pred_aa[None, ...]
        pred_face = pred_face[None, ...]
    S, C, T, _ = pred_aa.shape
    gt_aa_exp = np.broadcast_to(gt_aa[None, ...], (S, C, T, 141)).copy()
    gt_face_exp = np.broadcast_to(gt_face[None, ...], (S, C, T, 51)).copy()

    # Flatten (S, C) -> N = S * C for equal-frame pooled evaluation
    p_aa = torch.from_numpy(pred_aa.reshape(S * C, T, 141)).double()
    g_aa = torch.from_numpy(gt_aa_exp.reshape(S * C, T, 141)).double()
    p_face = torch.from_numpy(pred_face.reshape(S * C, T, 51)).double()
    g_face = torch.from_numpy(gt_face_exp.reshape(S * C, T, 51)).double()

    p_mat = _aa_to_mat(p_aa)
    g_mat = _aa_to_mat(g_aa)

    # Full-sequence kinematics so seam diffs at t=30,40,... are well-defined
    p_vel, _, p_jerk = _so3_vel_acc_jerk_deg(p_mat)
    g_vel, _, g_jerk = _so3_vel_acc_jerk_deg(g_mat)
    # Jerk index k spans frames [k, k+1, k+2, k+3]; endpoint frame = k + 3.
    # Seam frames for stride=10 starting at frame 30 are 30, 40, ..., 170.
    # A 4-frame jerk crosses a seam at frame b iff endpoint in {b, b+1, b+2}.
    seam_endpoints = set()
    for b in range(first_window_len, T, seam_stride):
        seam_endpoints.update([b, b + 1, b + 2])
    endpoint_frames = np.arange(3, T)
    is_seam = np.array([f in seam_endpoints for f in endpoint_frames], dtype=bool)

    def _stage_report(t0: int, t1: int) -> Dict:
        pm = p_mat[:, t0:t1]
        gm = g_mat[:, t0:t1]
        ang_err = _geodesic_deg(pm, gm)  # [N, L, 47]
        pck_all = float((ang_err < (0.5 * RAD2DEG)).double().mean().item())
        all_rms = float(torch.sqrt(ang_err.square().mean()).item())
        arm_rms = float(torch.sqrt(ang_err[:, :, ARM_IDX].square().mean()).item())
        fin_rms = float(torch.sqrt(ang_err[:, :, FINGER_IDX].square().mean()).item())
        torso_rms = float(torch.sqrt(ang_err[:, :, TORSO_IDX].square().mean()).item())

        # Speed & jerk on indices whose endpoints lie within [t0+3, t1) (for full/first30)
        # or [t0, t1) for later150 (matching benchmark convention where later150 includes seam at 30)
        if t0 == 0:
            j_mask = (endpoint_frames >= t0 + 3) & (endpoint_frames < t1)
            v_start, v_end = t0, t1 - 1
        else:
            j_mask = (endpoint_frames >= t0) & (endpoint_frames < t1)
            v_start, v_end = t0 - 1, t1 - 1

        j_idx = np.where(j_mask)[0]
        j_seam_idx = np.where(j_mask & is_seam)[0]
        j_intra_idx = np.where(j_mask & (~is_seam))[0]

        def _dyn_group(jts: List[int]) -> Dict:
            pv = p_vel[:, v_start:v_end, jts]
            gv = g_vel[:, v_start:v_end, jts]
            pv_rms = float(torch.sqrt(pv.square().sum(dim=-1).mean()).item())
            gv_rms = float(torch.sqrt(gv.square().sum(dim=-1).mean()).item())

            # Peak speed retention per sequence (useful for reconstruction audit)
            pv_mag = torch.linalg.vector_norm(pv, dim=-1).mean(dim=-1)  # [N, L-1]
            gv_mag = torch.linalg.vector_norm(gv, dim=-1).mean(dim=-1)
            peak_idx = gv_mag.argmax(dim=-1, keepdim=True)
            peak_ret = float((pv_mag.gather(1, peak_idx) / gv_mag.gather(1, peak_idx).clamp_min(1e-6)).mean().item())

            def _jstats(indices: np.ndarray) -> Dict:
                if len(indices) == 0:
                    return {}
                pj = p_jerk[:, indices][:, :, jts]
                gj = g_jerk[:, indices][:, :, jts]
                p_rms = float(torch.sqrt(pj.square().sum(dim=-1).mean()).item())
                g_rms = float(torch.sqrt(gj.square().sum(dim=-1).mean()).item())
                m_rms = float(torch.sqrt((pj - gj).square().sum(dim=-1).mean()).item())
                return {
                    "pred_rms": p_rms,
                    "gt_rms": g_rms,
                    "ratio_to_gt": p_rms / max(g_rms, 1e-9),
                    "matched_err_rms": m_rms,
                }

            p_amp = float(torch.sqrt(_block_amplitude_deg(pm, jts).square().mean()).item())
            g_amp = float(torch.sqrt(_block_amplitude_deg(gm, jts).square().mean()).item())
            return {
                "speed_pred_rms": pv_rms,
                "speed_gt_rms": gv_rms,
                "speed_ratio": pv_rms / max(gv_rms, 1e-9),
                "peak_speed_retention": peak_ret,
                "jerk_all": _jstats(j_idx),
                "jerk_intra": _jstats(j_intra_idx),
                "jerk_seam": _jstats(j_seam_idx),
                "amp_pred_deg": p_amp,
                "amp_gt_deg": g_amp,
                "amp_abs_dev_deg": abs(p_amp - g_amp),
            }

        # Face metrics
        pf = p_face[:, t0:t1]
        gf = g_face[:, t0:t1]
        face_all_rmse = float(torch.sqrt((pf - gf).square().mean()).item())
        mouth_mse = float((pf[:, :, MOUTH_JAW_IDX] - gf[:, :, MOUTH_JAW_IDX]).square().mean().item())
        upper_rmse = float(torch.sqrt((pf[:, :, UPPER_FACE_IDX] - gf[:, :, UPPER_FACE_IDX]).square().mean()).item())

        # Face jerk (raw coeff / s^3)
        pf_full = p_face
        gf_full = g_face
        pf_j = (pf_full[:, 3:] - 3 * pf_full[:, 2:-1] + 3 * pf_full[:, 1:-2] - pf_full[:, :-3]) * (FPS ** 3)
        gf_j = (gf_full[:, 3:] - 3 * gf_full[:, 2:-1] + 3 * gf_full[:, 1:-2] - gf_full[:, :-3]) * (FPS ** 3)
        uf_pj = float(torch.sqrt(pf_j[:, j_idx][:, :, UPPER_FACE_IDX].square().mean()).item())
        uf_gj = float(torch.sqrt(gf_j[:, j_idx][:, :, UPPER_FACE_IDX].square().mean()).item())
        mj_pj = float(torch.sqrt(pf_j[:, j_idx][:, :, MOUTH_JAW_IDX].square().mean()).item())
        mj_gj = float(torch.sqrt(gf_j[:, j_idx][:, :, MOUTH_JAW_IDX].square().mean()).item())

        return {
            "pck_all": pck_all,
            "pose_rms_deg": {"all": all_rms, "arm": arm_rms, "finger": fin_rms, "torso": torso_rms},
            "arm": _dyn_group(ARM_IDX),
            "finger": _dyn_group(FINGER_IDX),
            "face": {
                "all_rmse": face_all_rmse,
                "mouth_jaw_mse": mouth_mse,
                "mouth_jaw_rmse": math.sqrt(mouth_mse),
                "upper_face_rmse": upper_rmse,
                "upper_face_jerk_pred": uf_pj,
                "upper_face_jerk_gt": uf_gj,
                "upper_face_jerk_ratio": uf_pj / max(uf_gj, 1e-9),
                "mouth_jaw_jerk_pred": mj_pj,
                "mouth_jaw_jerk_gt": mj_gj,
                "mouth_jaw_jerk_ratio": mj_pj / max(mj_gj, 1e-9),
            },
        }

    return {
        "full": _stage_report(0, T),
        "first30": _stage_report(0, min(first_window_len, T)),
        "later150": _stage_report(min(first_window_len, T), T),
    }


def format_report_summary(name: str, report: Dict) -> str:
    lines = [f"=== {name} ==="]
    for stage in ("full", "first30", "later150"):
        r = report[stage]
        p = r["pose_rms_deg"]
        arm = r["arm"]
        fin = r["finger"]
        f = r["face"]
        ja = arm["jerk_all"]
        ji = arm["jerk_intra"]
        js = arm["jerk_seam"]
        seam_str = (
            f"seam={js['pred_rms']:.0f}({js['ratio_to_gt']:.2f}x,err={js['matched_err_rms']:.0f})"
            if js
            else "seam=N/A"
        )
        lines.append(
            f"  [{stage:8s}] PCK={r['pck_all']*100:5.2f}% | RMS all={p['all']:5.2f} arm={p['arm']:5.2f} fin={p['finger']:5.2f} deg"
            f" | arm_amp={arm['amp_pred_deg']:5.2f}/{arm['amp_gt_deg']:5.2f}"
        )
        lines.append(
            f"             arm_jerk: all={ja['pred_rms']:.0f}/{ja['gt_rms']:.0f}({ja['ratio_to_gt']:.2f}x,err={ja['matched_err_rms']:.0f})"
            f" intra={ji['pred_rms']:.0f}({ji['ratio_to_gt']:.2f}x) {seam_str}"
            f" | peak_ret={arm['peak_speed_retention']*100:.1f}%"
        )
        lines.append(
            f"             fin_jerk: all={fin['jerk_all']['pred_rms']:.0f}({fin['jerk_all']['ratio_to_gt']:.2f}x)"
            f" | face: all={f['all_rmse']:.4f} mouth_mse={f['mouth_jaw_mse']:.6f} upper_jerk={f['upper_face_jerk_pred']:.1f}({f['upper_face_jerk_ratio']:.2f}x)"
        )
    return "\n".join(lines)


def evaluate_saved_baselines(benchmark_dir: Path = BENCHMARK_DIR) -> Dict[str, Dict]:
    """Re-score saved Official DiffSHEG and FM E9 180-frame rollouts on identical code."""
    ref = load_benchmark_reference(benchmark_dir)
    # Official windows: [2, 4, 6, 34, 192] -> 6 windows of 30 new frames (first 30, then [4:34] x 5)
    # E9 windows:       [2, 4, 16, 34, 192] -> first 30, then [20:30] x 15
    e9_win = np.load(benchmark_dir / "e9_windows.npy")
    off_win = np.load(benchmark_dir / "official_windows.npy")

    def _stitch_e9(w):
        # w: [2, 4, 16, 34, 192] normalized with e9 stats
        parts = [w[:, :, 0, :30, :]]
        for k in range(1, 16):
            parts.append(w[:, :, k, 20:30, :])
        seq = np.concatenate(parts, axis=2)  # [2, 4, 180, 192]
        aa_std = np.maximum(ref["aa_std"], 1e-2)
        aa = seq[..., :141] * aa_std + ref["aa_mean"]
        face = seq[..., 141:] * ref["face_std"] + ref["face_mean"]
        return aa, face

    def _stitch_official(w):
        # w: [2, 4, 6, 34, 192] normalized with official stats
        raw_ref = np.load(benchmark_dir / "score_reference.npz")
        parts = [w[:, :, 0, :30, :]]
        for k in range(1, 6):
            parts.append(w[:, :, k, 4:34, :])
        seq = np.concatenate(parts, axis=2)
        aa_std = np.maximum(raw_ref["official_aa_std"].astype(np.float32), 1e-2)
        aa = seq[..., :141] * aa_std + raw_ref["official_aa_mean"].astype(np.float32)
        face = seq[..., 141:] * raw_ref["official_face_std"].astype(np.float32) + raw_ref["official_face_mean"].astype(np.float32)
        return aa, face

    e9_aa, e9_face = _stitch_e9(e9_win)
    off_aa, off_face = _stitch_official(off_win)
    return {
        "official": evaluate_predictions(off_aa, off_face, ref["gt_aa"], ref["gt_face"]),
        "e9": evaluate_predictions(e9_aa, e9_face, ref["gt_aa"], ref["gt_face"]),
    }


if __name__ == "__main__":
    baselines = evaluate_saved_baselines()
    for k, rep in baselines.items():
        print(format_report_summary(k.upper(), rep))
