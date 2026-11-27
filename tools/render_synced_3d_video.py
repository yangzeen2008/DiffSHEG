"""Render 15 FPS synchronized-audio 5-way side-by-side 3D skeleton MP4 comparison video.

Compares GT | Official | FM_E9 | LFM_v3c_c155 | LFM_v4d4_c135 with live 3D wrist
jerk readout and synchronized original WAV audio (12.0s = frames 100..280).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.auto_jitter_judge import load_saved_official_and_e9
from tools.eval_holistic_benchmark import load_benchmark_reference
from tools.export_and_visualize_phase2 import HAND_EDGES, UPPER_BODY_EDGES, aa_to_fk_pos
from utils.beat_fk import BeatUpperBodyFK, WRIST_CANON_IDX


def render_clip_mp4(clip_idx: int, clip_stem: str, wav_path: Path, out_mp4: Path, fk: BeatUpperBodyFK, models_aa: dict) -> None:
    pos_map = {nm: aa_to_fk_pos(arr, fk) for nm, arr in models_aa.items()}
    # Compute instantaneous 3D wrist jerk (cm/s^3) per frame
    jerk_map = {}
    for nm, pos in pos_map.items():
        w = pos[:, WRIST_CANON_IDX, :]  # [180, 2, 3]
        j = np.linalg.norm(np.diff(w, n=3, axis=0) * (15.0 ** 3), axis=-1).mean(axis=-1)
        j_pad = np.pad(j, (2, 1), mode="edge")
        jerk_map[nm] = j_pad

    names = list(pos_map.keys())
    colors = {
        "GT": "#111111",
        "Official": "#555555",
        "FM_E9": "#d62728",
        "LFM_v3c_c155": "#1f77b4",
        "LFM_v4d4_c135": "#2ca02c",
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="diffsheg_mp4_"))
    try:
        fig, axes = plt.subplots(1, len(names), figsize=(15, 4.0), dpi=120)
        for f in range(180):
            for idx, nm in enumerate(names):
                ax = axes[idx]
                ax.cla()
                p = pos_map[nm][f] - pos_map[nm][f, 0:1]
                col = colors.get(nm, "#1f77b4")
                for u, v in HAND_EDGES:
                    ax.plot([p[u, 0], p[v, 0]], [p[u, 1], p[v, 1]], color=col, linewidth=0.9, alpha=0.55)
                for u, v in UPPER_BODY_EDGES:
                    ax.plot([p[u, 0], p[v, 0]], [p[u, 1], p[v, 1]], color=col, linewidth=2.5, alpha=0.95)
                key_j = [0, 2, 4, 5, 6, 26, 27, 28]
                ax.scatter(p[key_j, 0], p[key_j, 1], color=col, s=18, zorder=5)
                ax.scatter(p[WRIST_CANON_IDX, 0], p[WRIST_CANON_IDX, 1], color="#ff7f0e", s=30, zorder=6)

                jk = jerk_map[nm][f]
                jk_col = "#d62728" if jk > 20000 else "#222222"
                ax.set_title(f"{nm}\nwrist jerk: {jk:,.0f}", fontsize=9.5, fontweight="bold", color=jk_col)
                ax.set_xlim(-65, 65)
                ax.set_ylim(-25, 75)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cccccc")

            fig.suptitle(f"{clip_stem} (seed 144123) | t = {f/15.0:5.2f}s / 12.00s | 15 FPS Synced Audio", fontsize=11)
            fig.tight_layout()
            fig.savefig(tmp_dir / f"frame_{f:04d}.png")
        plt.close(fig)

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        start_sec = 100.0 / 15.0  # exact physical alignment to frames [100..280)
        cmd = [
            "ffmpeg", "-y",
            "-framerate", "15",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-ss", f"{start_sec:.6f}", "-t", "12.0", "-i", str(wav_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Rendered synced-audio 3D comparison MP4: {out_mp4}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ref = load_benchmark_reference()
    fk = BeatUpperBodyFK()
    (off_aa, _), (e9_aa, _) = load_saved_official_and_e9(ref)
    v3c_aa = np.load("checkpoints/beat/beat_latent_fm_v3_clean/pred_aa_cfg_1.55_blend4.npy")
    v4d4_aa = np.load("checkpoints/beat/beat_latent_fm_v4_ds4/pred_aa_cfg_1.35_blend4.npy")

    clips = [
        (0, "2_scott_0_93_93", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.wav")),
        (2, "4_lawrence_0_94_94", Path("data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/4/4_lawrence_0_94_94.wav")),
    ]
    out_dir = Path("bvh_output/latent_fm_phase3_best/synced_videos")
    for c_idx, stem, wav_p in clips:
        models_aa = {
            "GT": ref["gt_aa"][c_idx],
            "Official": off_aa[0, c_idx],
            "FM_E9": e9_aa[0, c_idx],
            "LFM_v3c_c155": v3c_aa[0, c_idx],
            "LFM_v4d4_c135": v4d4_aa[0, c_idx],
        }
        render_clip_mp4(c_idx, stem, wav_p, out_dir / f"{stem}__5way_synced_compare.mp4", fk, models_aa)


if __name__ == "__main__":
    main()
