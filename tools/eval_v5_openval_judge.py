"""Evaluate beat_latent_fm_v5_ds2_smooth on the exact open-val 8-gate Auto Jitter Judge."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from tools.auto_jitter_judge import judge_candidate
from tools.eval_holistic_benchmark import load_benchmark_reference
from tools.train_latent_fm import load_vae, run_rolling_benchmark
from utils.beat_fk import BeatUpperBodyFK


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = load_benchmark_reference()
    fk = BeatUpperBodyFK()

    vae_ckpt = Path("checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt")
    lfm_ckpt = Path("checkpoints/beat/beat_latent_fm_v5_ds2_smooth/latent_fm_best.pt")
    vae, _ = load_vae(vae_ckpt, device)
    ck = torch.load(lfm_ckpt, map_location=device)
    largs = ck["args"]
    model = DirectedLatentFlowModel(
        ges_latent_dim=vae.ges_latent_dim,
        exp_latent_dim=vae.exp_latent_dim,
        num_speakers=30,
        exp_dim=256, exp_layers=6, exp_heads=4,
        ges_dim=384, ges_layers=8, ges_heads=6,
        dropout=float(largs.get("dropout", 0.10)),
        attn_type=str(largs.get("attn_type", "rope_conformer")),
        use_expr_to_ges=not bool(largs.get("no_expr_to_ges", False)),
        pred_type=str(largs.get("pred_type", "x0")),
        ges_downsample=int(vae.ges_downsample),
        per_token_cond=bool(largs.get("per_token_cond", True)),
        ges_adaln_smooth=bool(largs.get("ges_adaln_smooth", True)),
    ).to(device)
    model.load_state_dict(ck["ema_model"])
    model.eval()
    matcher = LatentFlowMatcher(pred_type=str(largs.get("pred_type", "x0")))
    lat_stats = ck["lat_stats"]

    print(f"Loaded {lfm_ckpt} (best epoch={ck.get('epoch')})")
    out = {"best_epoch": ck.get("epoch"), "results": {}}

    configs = [
        ("v5_b0_c100", 1.0, 0),
        ("v5_b4_c100", 1.0, 4),
        ("v5_b4_c125", 1.25, 4),
        ("v5_b4_c135", 1.35, 4),
        ("v5_b4_c155", 1.55, 4),
        ("v5_b4_c170", 1.70, 4),
    ]
    print(f"\n{'Config':12s} | {'Gates':5s} | {'Score':5s} | {'PCK':6s} | {'Arm':5s} | {'Fin':5s} | {'Amp':5s} | {'ArmPSD L/M/H':15s} | {'WrPSD H':7s} | {'WSpk%':5s} | {'Trem':4s} | {'S/I':4s} | {'Mouth':8s}")
    print("-" * 124)
    for tag, cfg, blend in configs:
        paa, pface, _, _ = run_rolling_benchmark(
            model, matcher, vae, lat_stats, ref, device,
            seeds=(144123, 244123), steps=10, cfg_scale=cfg, lookahead_blend_frames=blend,
        )
        res = judge_candidate(tag, paa, pface, ref, fk)
        g = res["gates"]
        n_pass = sum(1 for v in g.values() if v)
        failed = [k for k, v in g.items() if not v]
        out["results"][tag] = {k: v for k, v in res.items() if not k.startswith("_")}
        apsd = res["arm_psd_vs_gt"]
        wpsd = res["wrist_psd_vs_gt"]
        print(
            f"{tag:12s} | {n_pass:d}/8   | {res['composite_score']:5.2f} | "
            f"{res['pck_full']:5.2f}% | {res['arm_rms_full']:5.2f} | {res['fin_rms_full']:5.2f} | "
            f"{res['amp_full']:5.2f} | {apsd['low_0_2hz']:.2f}/{apsd['mid_2_4hz']:.2f}/{apsd['high_4_7.5hz']:.2f}  | "
            f"{wpsd['high_4_7.5hz']:7.2f} | {res['wrist_spike_rate_gt_p95']*100:5.1f} | {res['tremor_reversal_ratio']:4.2f} | "
            f"{res['seam_to_intra']:4.2f} | {res['mouth_mse']:.6f}  fail={failed}"
        )

    out_p = Path("logs/c010_v5_ds2_smooth_openval/judge_report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved open-val 8-gate report to {out_p}")


if __name__ == "__main__":
    main()
