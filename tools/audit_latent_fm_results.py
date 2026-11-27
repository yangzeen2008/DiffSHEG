"""Per-recording breakdown, multi-seed diversity, and pure GPU timing audit for Latent FM."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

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


def main():
    ref = load_benchmark_reference()
    bdir = Path("bvh_output/official_diffsheg/official_e9_rolling_val_v2_run01")
    e9_win = np.load(bdir / "e9_windows.npy")
    parts = [e9_win[:, :, 0, :30, :]] + [e9_win[:, :, k, 20:30, :] for k in range(1, 16)]
    e9_seq = np.concatenate(parts, axis=2)
    e9_aa = e9_seq[..., :141] * np.maximum(ref["aa_std"], 1e-2) + ref["aa_mean"]
    e9_face = e9_seq[..., 141:] * ref["face_std"] + ref["face_mean"]

    off_win = np.load(bdir / "official_windows.npy")
    raw_ref = np.load(bdir / "score_reference.npz")
    oparts = [off_win[:, :, 0, :30, :]] + [off_win[:, :, k, 4:34, :] for k in range(1, 6)]
    off_seq = np.concatenate(oparts, axis=2)
    off_aa = off_seq[..., :141] * np.maximum(raw_ref["official_aa_std"].astype(np.float32), 1e-2) + raw_ref["official_aa_mean"].astype(np.float32)
    off_face = off_seq[..., 141:] * raw_ref["official_face_std"].astype(np.float32) + raw_ref["official_face_mean"].astype(np.float32)

    save_dir = Path("checkpoints/beat/beat_latent_fm_v1")
    lfm0_aa = np.load(save_dir / "pred_aa_cfg_1.00_blend0.npy")
    lfm0_face = np.load(save_dir / "pred_face_cfg_1.00_blend0.npy")
    lfm4_aa = np.load(save_dir / "pred_aa_cfg_1.00_blend4.npy")
    lfm4_face = np.load(save_dir / "pred_face_cfg_1.00_blend4.npy")

    audit = {"per_recording": {}, "diversity": {}, "gpu_timing": {}}

    print("=== PER-RECORDING BREAKDOWN (2 seeds pooled per clip, full 180f) ===")
    for i, cname in enumerate(CLIP_NAMES):
        print(f"\n[{cname}]")
        audit["per_recording"][cname] = {}
        for tag, aa, fc in [
            ("Official", off_aa, off_face),
            ("E9      ", e9_aa, e9_face),
            ("LFM-b0  ", lfm0_aa, lfm0_face),
            ("LFM-b4  ", lfm4_aa, lfm4_face),
        ]:
            rep = evaluate_predictions(aa[:, i : i + 1], fc[:, i : i + 1], ref["gt_aa"][i : i + 1], ref["gt_face"][i : i + 1])
            r = rep["full"]
            r1 = rep["first30"]
            arm_rms = r["pose_rms_deg"]["arm"]
            amp_p = r["arm"]["amp_pred_deg"]
            amp_g = r["arm"]["amp_gt_deg"]
            ja = r["arm"]["jerk_all"]
            ji = r["arm"]["jerk_intra"]
            js = r["arm"]["jerk_seam"]
            j1 = r1["arm"]["jerk_all"]
            mmse = r["face"]["mouth_jaw_mse"]
            ufj = r["face"]["upper_face_jerk_ratio"]
            print(
                f"  {tag}: arm_rms={arm_rms:5.2f} amp={amp_p:5.2f}/{amp_g:5.2f} | "
                f"f30_j={j1['ratio_to_gt']:.2f}x all_j={ja['pred_rms']:6.0f}({ja['ratio_to_gt']:.2f}x) "
                f"intra={ji['ratio_to_gt']:.2f}x seam={js['ratio_to_gt']:.2f}x | "
                f"mouth={mmse:.6f} uf_j={ufj:.2f}x"
            )
            audit["per_recording"][cname][tag.strip()] = {
                "arm_rms_deg": arm_rms,
                "amp_pred_deg": amp_p,
                "amp_gt_deg": amp_g,
                "first30_arm_jerk_ratio": j1["ratio_to_gt"],
                "full_arm_jerk_rms": ja["pred_rms"],
                "full_arm_jerk_ratio": ja["ratio_to_gt"],
                "intra_arm_jerk_ratio": ji["ratio_to_gt"],
                "seam_arm_jerk_ratio": js["ratio_to_gt"],
                "mouth_jaw_mse": mmse,
                "upper_face_jerk_ratio": ufj,
            }

    print("\n=== MULTI-SEED DIVERSITY (SO(3) RMS deg between seed 144123 and 244123) ===")
    for tag, aa in [("Official", off_aa), ("E9", e9_aa), ("LFM-b0", lfm0_aa), ("LFM-b4", lfm4_aa)]:
        m0 = _aa_to_mat(torch.from_numpy(aa[0]).double())
        m1 = _aa_to_mat(torch.from_numpy(aa[1]).double())
        d = _geodesic_deg(m0, m1)
        all_div = float(torch.sqrt(d.square().mean()).item())
        arm_div = float(torch.sqrt(d[:, :, ARM_IDX].square().mean()).item())
        print(f"  {tag:8s}: all_div={all_div:5.2f} deg | arm_div={arm_div:5.2f} deg")
        audit["diversity"][tag] = {"all_div_deg": all_div, "arm_div_deg": arm_div}

    # Pure GPU timing: batch=4 x 16 windows (720 frames) AND batch=1 x 16 windows (180 frames)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, _ = load_vae(Path("checkpoints/beat/beat_temporal_vae_v1/vae_best.pt"), dev)
    ck = torch.load(save_dir / "latent_fm_best.pt", map_location=dev)
    model = DirectedLatentFlowModel(ges_latent_dim=64, exp_latent_dim=32).to(dev)
    model.load_state_dict(ck["ema_model"])
    model.eval()
    matcher = LatentFlowMatcher()

    mel_k = torch.from_numpy(ref["mel"][:, 0]).to(dev)
    hub_k = torch.from_numpy(ref["hubert"][:, 0]).to(dev)
    spk = torch.from_numpy(ref["speaker"]).to(dev)

    # Warmup
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
        _ = matcher.sample(model, (4, 9, 64), (4, 17, 32), mel_k, hub_k, spk, steps=25)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    for bs in (1, 4):
        m_in, h_in, s_in = mel_k[:bs], hub_k[:bs], spk[:bs]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            for _ in range(16):
                with torch.cuda.amp.autocast(enabled=(dev.type == "cuda"), dtype=torch.bfloat16):
                    zg, ze = matcher.sample(model, (bs, 9, 64), (bs, 17, 32), m_in, h_in, s_in, steps=25)
                _ = vae.decode_gesture(zg.float(), target_len=34, pad=(1, 1))
                _ = vae.decode_expression(ze.float(), target_len=34, pad=(0, 0))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        total_frames = bs * 180
        print(
            f"\n[GPU Speed batch={bs}] 16 windows ({total_frames} frames, 25 Heun steps = 50 NFE/win): "
            f"{dt:.2f}s | {dt / 16 * 1000:.1f} ms/window | {total_frames / dt:.1f} FPS"
        )
        audit["gpu_timing"][f"batch_{bs}"] = {
            "total_seconds_16win": dt,
            "ms_per_window": dt / 16 * 1000.0,
            "fps": total_frames / dt,
        }

    with open(save_dir / "detailed_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"\nSaved detailed audit to {save_dir / 'detailed_audit.json'}")


if __name__ == "__main__":
    main()
