"""Round 4: Controlled single-variable ablations for Directed Latent Flow Matching.

Runs matched-budget (45 epochs, identical seed/data/VAE v2/eval contract)
ablations isolating each core architectural & training contribution:
  0) Matched-budget Reference (45 ep full v2 recipe, plus free non-EMA vs EMA check)
  1) v-prediction vs x0-prediction (--pred_type v)
  2) Linear Attention vs RoPE+DepthwiseConv1d Conformer (--attn_type linear)
  3) Without Directed Expression -> Gesture conditioning (--no_expr_to_ges)
  4) Without Causal Prefix Drift Augmentation (--no_prefix_drift)

Produces a unified JSON & Markdown comparison table under
logs/c010_round4_ablations_20261127/.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from tools.eval_holistic_benchmark import load_benchmark_reference
from tools.train_latent_fm import load_vae, run_rolling_benchmark

VAE_CKPT = "checkpoints/beat/beat_temporal_vae_v2/vae_best.pt"
OUT_ROOT = Path("checkpoints/beat/ablations_lfm_v2")
LOG_DIR = Path("logs/c010_round4_ablations_20261127")

COMMON_FLAGS = [
    "--vae_ckpt", VAE_CKPT,
    "--epochs", "30",
    "--batch_size", "256",
    "--lr", "3e-4",
    "--weight_decay", "1e-2",
    "--dropout", "0.12",
    "--audio_specaug_prob", "0.40",
    "--audio_drop_prob", "0.12",
    "--decoded_loss_weight", "0.0",
    "--sample_steps", "10",
    "--eval_every", "15",
    "--seed", "1234",
]

ABLATIONS = [
    ("ref_30ep_full", []),
    ("ab1_v_pred", ["--pred_type", "v"]),
    ("ab2_linear_attn", ["--attn_type", "linear"]),
    ("ab3_no_expr2ges", ["--no_expr_to_ges"]),
    ("ab4_no_prefix_drift", ["--no_prefix_drift"]),
]


def eval_non_ema_from_ckpt(ckpt_path: Path, vae_ckpt: Path, device: torch.device):
    """Exact same-step non-EMA vs EMA comparison from a single saved checkpoint."""
    vae, _ = load_vae(vae_ckpt, device)
    ck = torch.load(ckpt_path, map_location=device)
    cargs = ck["args"]
    model = DirectedLatentFlowModel(
        ges_latent_dim=vae.ges_latent_dim,
        exp_latent_dim=vae.exp_latent_dim,
        dropout=float(cargs.get("dropout", 0.12)),
        attn_type=str(cargs.get("attn_type", "rope_conformer")),
        use_expr_to_ges=not bool(cargs.get("no_expr_to_ges", False)),
        pred_type=str(cargs.get("pred_type", "x0")),
    ).to(device)
    matcher = LatentFlowMatcher(pred_type=str(cargs.get("pred_type", "x0")))
    ref = load_benchmark_reference()
    out = {}
    for key in ("model", "ema_model"):
        model.load_state_dict(ck[key])
        model.eval()
        _, _, rep_b0, _ = run_rolling_benchmark(
            model, matcher, vae, ck["lat_stats"], ref, device,
            seeds=(144123, 244123), steps=10, cfg_scale=1.0, lookahead_blend_frames=0,
        )
        _, _, rep_b4, _ = run_rolling_benchmark(
            model, matcher, vae, ck["lat_stats"], ref, device,
            seeds=(144123, 244123), steps=10, cfg_scale=1.0, lookahead_blend_frames=4,
        )
        out[key] = {"blend0": rep_b0, "blend4": rep_b4}
    return out


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    summary = {}
    for name, extra in ABLATIONS:
        save_dir = OUT_ROOT / name
        comp_file = save_dir / "benchmark_comparison.json"
        if comp_file.exists():
            print(f"[Skip] {name} already completed at {comp_file}")
        else:
            cmd = [py, "-u", "tools/train_latent_fm.py", "--save_dir", str(save_dir)] + COMMON_FLAGS + extra
            print(f"\n================ RUNNING ABLATION: {name} ================")
            print("CMD:", " ".join(cmd))
            t0 = time.time()
            subprocess.run(cmd, check=True)
            print(f"[Done] {name} finished in {time.time() - t0:.1f}s")

        with open(comp_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        summary[name] = data["latent_fm"]

    # Free exact same-step EMA vs non-EMA ablation on ref_30ep_full
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ RUNNING EXACT SAME-STEP EMA vs NON-EMA CHECK ================")
    ema_check = eval_non_ema_from_ckpt(OUT_ROOT / "ref_30ep_full" / "latent_fm_best.pt", Path(VAE_CKPT), device)
    summary["ab5_no_ema_same_step"] = {
        "cfg_1.00_blend0": {"metrics": ema_check["model"]["blend0"]},
        "cfg_1.00_blend4": {"metrics": ema_check["model"]["blend4"]},
    }

    with open(LOG_DIR / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print clean markdown table
    rows = []
    header = "| Variant (30 ep, Heun10-b4) | PCK | ArmRMS | FinRMS | Amp | ArmJerk(all/int/seam) | MouthMSE | UF_Jerk |"
    sep = "|---|---:|---:|---:|---:|---|---:|---:|"
    rows.extend([header, sep])
    for name in [a[0] for a in ABLATIONS] + ["ab5_no_ema_same_step"]:
        m = summary[name]["cfg_1.00_blend4"]["metrics"]
        rf, rl = m["full"], m["later150"]
        ja = rf["arm"]["jerk_all"]["ratio_to_gt"]
        ji = rl["arm"]["jerk_intra"]["ratio_to_gt"]
        js = rl["arm"]["jerk_seam"]["ratio_to_gt"]
        rows.append(
            f"| `{name}` | {rf['pck_all']*100:.2f}% | {rf['pose_rms_deg']['arm']:.2f}° | "
            f"{rf['pose_rms_deg']['finger']:.2f}° | {rf['arm']['amp_pred_deg']:.2f}° | "
            f"{ja:.2f}x / {ji:.2f}x / {js:.2f}x | {rf['face']['mouth_jaw_mse']:.6f} | "
            f"{rf['face']['upper_face_jerk_ratio']:.2f}x |"
        )

    table_md = "\n".join(rows)
    (LOG_DIR / "ablation_table.md").write_text(table_md + "\n", encoding="utf-8")
    print("\n================ ROUND 4 ABLATION SUMMARY ================\n" + table_md)


if __name__ == "__main__":
    main()
