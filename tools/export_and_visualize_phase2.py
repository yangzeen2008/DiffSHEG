"""Export canonical 15 FPS BVH files and render 3D upper-body visual verification sheets.

Generates:
1. Canonical 15 FPS BEAT BVH files for Scott 93, Lawrence 94, Lawrence 90 (seed 144123)
   comparing GT, Official, FM_E9, and the Phase-II winning LFM.
2. wrist_trajectory_zoom.png: Zoomed 3D Right-Wrist Y/X height & lateral trajectories
   and frame-to-frame speed across multiple 10-frame seams (directly visualizes sawtooth
   micro-jitter in E9 and seam teleports in Official vs smooth arcs in LFM).
3. skeleton_filmstrip.png: 4-row (GT, Official, FM_E9, Winner LFM) x 6-frame front-view
   3D upper-body skeleton comparison verifying natural posture and expressive range.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import datasets.rotation_converter as rot_cvt
from tools.auto_jitter_judge import load_saved_official_and_e9
from tools.eval_holistic_benchmark import load_benchmark_reference
from tools.round1_lfm_sweep_and_bvh import write_canonical_bvh
from utils.beat_fk import BeatUpperBodyFK, WRIST_CANON_IDX


# Upper-body torso + arm bone pairs in canonical 47-joint indices
# Indices from CANONICAL_SPINE_NECK_141_JOINTS:
# 0:Spine, 1:Neck, 2:Neck1, 3:RShoulder, 4:RArm, 5:RArm1, 6:RHand,
# 25:LShoulder, 26:LArm, 27:LArm1, 28:LHand
UPPER_BODY_EDGES = [
    (0, 1), (1, 2),
    (0, 3), (3, 4), (4, 5), (5, 6),
    (0, 25), (25, 26), (26, 27), (27, 28),
]
# Hand bone fan from wrists (6 -> right fingers, 28 -> left fingers)
HAND_EDGES = [
    (6, 7), (7, 8), (8, 9),
    (6, 11), (11, 12), (12, 13),
    (6, 15), (15, 16), (16, 17),
    (6, 19), (19, 20), (20, 21),
    (6, 22), (22, 23), (23, 24),
    (28, 29), (29, 30), (30, 31),
    (28, 33), (33, 34), (34, 35),
    (28, 37), (37, 38), (38, 39),
    (28, 41), (41, 42), (42, 43),
    (28, 44), (44, 45), (45, 46),
]


def aa_to_fk_pos(aa_180: np.ndarray, fk: BeatUpperBodyFK) -> np.ndarray:
    """[180, 141] -> [180, 47, 3] in cm."""
    aa_t = torch.from_numpy(aa_180.astype(np.float32)).reshape(1, -1, 47, 3)
    mats = rot_cvt.axis_angle_to_matrix(aa_t)
    with torch.no_grad():
        pos = fk(mats)[0].numpy()
    return pos


def render_wrist_trajectory_zoom(pos_map: dict, out_path: Path, clip_label: str) -> None:
    """Zoomed 4-second 3D wrist trajectory + speed showing micro-tremor vs smooth arcs."""
    t_sec = np.arange(180) / 15.0
    sl = slice(20, 95)  # 1.33s .. 6.33s (5 seconds, 7 seams!)
    ts = t_sec[sl]

    colors = {
        "GT": ("#111111", 2.2, "-"),
        "Official": ("#666666", 1.4, "--"),
        "FM_E9": ("#d62728", 1.5, "-"),
    }
    winner_keys = [k for k in pos_map.keys() if k not in colors]
    pal = ["#1f77b4", "#2ca02c", "#9467bd"]
    for i, wk in enumerate(winner_keys):
        colors[wk] = (pal[i % len(pal)], 2.0, "-")

    fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), dpi=160, sharex=True)
    rw_idx = WRIST_CANON_IDX[0]  # RHand
    lw_idx = WRIST_CANON_IDX[1]  # LHand

    for name, pos in pos_map.items():
        col, lw, ls = colors[name]
        # Right wrist vertical height Y (cm)
        axes[0].plot(ts, pos[sl, rw_idx, 1], color=col, linewidth=lw, linestyle=ls, label=name, alpha=0.9)
        # Left wrist vertical height Y (cm)
        axes[1].plot(ts, pos[sl, lw_idx, 1], color=col, linewidth=lw, linestyle=ls, label=name, alpha=0.9)
        # Combined wrist 3D speed (cm/s)
        vel = np.linalg.norm(np.diff(pos[:, [rw_idx, lw_idx], :], axis=0) * 15.0, axis=-1).mean(axis=-1)
        axes[2].plot(t_sec[1:][sl], vel[sl], color=col, linewidth=lw, linestyle=ls, label=name, alpha=0.9)

    for ax in axes:
        for sf in range(30, 95, 10):
            ax.axvline(sf / 15.0, color="#cccccc", linestyle=":", linewidth=0.9)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Right Wrist Height Y (cm)")
    axes[0].set_title(f"Zoomed 3D Wrist Trajectories & Speed ({clip_label}, seed 144123) [dotted = 10-frame seams]")
    axes[0].legend(loc="upper right", ncol=len(pos_map), fontsize=9)
    axes[1].set_ylabel("Left Wrist Height Y (cm)")
    axes[2].set_ylabel("Mean Wrist 3D Speed (cm/s)")
    axes[2].set_xlabel("Time (seconds)")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def render_skeleton_filmstrip(pos_map: dict, out_path: Path, clip_label: str) -> None:
    """4-row x 6-column front-view upper-body 3D skeleton comparison."""
    frame_ids = [15, 45, 75, 105, 135, 165]
    names = list(pos_map.keys())
    n_rows = len(names)
    n_cols = len(frame_ids)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 2.7 * n_rows), dpi=160)
    row_colors = {
        "GT": "#111111",
        "Official": "#555555",
        "FM_E9": "#d62728",
    }

    for r_idx, name in enumerate(names):
        pos = pos_map[name]  # [180, 47, 3]
        col = row_colors.get(name, "#1f77b4")
        # Compute center at Spine (idx 0)
        for c_idx, f in enumerate(frame_ids):
            ax = axes[r_idx, c_idx] if n_rows > 1 else axes[c_idx]
            p = pos[f] - pos[f, 0:1]  # center at Spine (0,0,0)
            # Front view: horizontal X vs vertical Y
            for u, v in HAND_EDGES:
                ax.plot([p[u, 0], p[v, 0]], [p[u, 1], p[v, 1]], color=col, linewidth=0.9, alpha=0.6)
            for u, v in UPPER_BODY_EDGES:
                ax.plot([p[u, 0], p[v, 0]], [p[u, 1], p[v, 1]], color=col, linewidth=2.4, alpha=0.95)
            # Highlight shoulders, elbows, wrists, head
            key_j = [0, 2, 4, 5, 6, 26, 27, 28]
            ax.scatter(p[key_j, 0], p[key_j, 1], color=col, s=16, zorder=5)
            ax.scatter(p[WRIST_CANON_IDX, 0], p[WRIST_CANON_IDX, 1], color="#ff7f0e", s=26, zorder=6)

            ax.set_xlim(-65, 65)
            ax.set_ylim(-25, 75)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"t = {f/15.0:.1f}s (f={f})", fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(name, fontsize=10, fontweight="bold")
            for sp in ax.spines.values():
                sp.set_edgecolor("#dddddd")

    fig.suptitle(f"3D Upper-Body Skeleton Filmstrip ({clip_label}, seed 144123, Front View X-Y)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--winner_name", type=str, required=True)
    parser.add_argument("--winner_aa", type=str, required=True)
    parser.add_argument("--out_bvh_dir", type=str, default="bvh_output/latent_fm_phase2_best")
    parser.add_argument("--out_vis_dir", type=str, default="logs/c010_phase2_visual_verify")
    args = parser.parse_args()

    ref = load_benchmark_reference()
    fk = BeatUpperBodyFK()
    (off_aa, _), (e9_aa, _) = load_saved_official_and_e9(ref)
    win_aa = np.load(args.winner_aa)

    # 1) Export canonical 15 FPS BVH files for Scott 93, Lawrence 94, Lawrence 90 (seed 144123)
    bvh_dir = Path(args.out_bvh_dir)
    templates = {
        0: ("2_scott_0_93_93", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.bvh")),
        2: ("4_lawrence_0_94_94", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/4/4_lawrence_0_94_94.bvh")),
        3: ("4_lawrence_0_90_90", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/4/4_lawrence_0_90_90.bvh")),
    }
    exported = []
    for c_idx, (cname, tpl) in templates.items():
        if not tpl.exists():
            print(f"[WARN] Template missing: {tpl}")
            continue
        for tag, seq in [
            ("gt", ref["gt_aa"][c_idx]),
            ("official_s144123", off_aa[0, c_idx]),
            ("e9_s144123", e9_aa[0, c_idx]),
            (f"{args.winner_name}_s144123", win_aa[0, c_idx]),
        ]:
            out_p = bvh_dir / f"{cname}__{tag}.bvh"
            write_canonical_bvh(seq, tpl, out_p, fps=15.0)
            exported.append(str(out_p))
    print(f"Exported {len(exported)} canonical 15 FPS BVH files to {bvh_dir}")

    # 2) Render 3D wrist trajectory zoom & skeleton filmstrip for Scott 93 and Lawrence 94
    vis_dir = Path(args.out_vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    for c_idx, label in [(0, "Scott_93"), (2, "Lawrence_94")]:
        pos_map = {
            "GT": aa_to_fk_pos(ref["gt_aa"][c_idx], fk),
            "Official": aa_to_fk_pos(off_aa[0, c_idx], fk),
            "FM_E9": aa_to_fk_pos(e9_aa[0, c_idx], fk),
            args.winner_name: aa_to_fk_pos(win_aa[0, c_idx], fk),
        }
        render_wrist_trajectory_zoom(pos_map, vis_dir / f"{label}_wrist_trajectory_zoom.png", label)
        render_skeleton_filmstrip(pos_map, vis_dir / f"{label}_skeleton_filmstrip.png", label)
    print(f"Saved 3D trajectory & skeleton verification PNGs to {vis_dir}")


if __name__ == "__main__":
    main()
