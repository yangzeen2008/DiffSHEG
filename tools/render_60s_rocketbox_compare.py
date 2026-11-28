"""Render 3x 60-Second (900-Frame) 4-Way Rocketbox 3D Character Comparison Videos with Synced Audio.

Clips (all from open-val 0_8_8 long recordings, 0 touch on test52 or unseen speaker 10):
  1) 2_scott_0_8_8    (60.0s, Scott)
  2) 4_lawrence_0_8_8 (60.0s, Lawrence)
  3) 1_wayne_0_8_8    (60.0s, Wayne)

Identical 4-way side-by-side dual-view layout (1920x788 @ 15 FPS + 60.0s synced AAC audio):
  Col 1: Ground Truth (Human)
  Col 2: FM E9 (Raw, Jittery)
  Col 3: Ours: LFM v3c (2x, 8/8)
  Col 4: Ours: LFM v4d4 (4x, Best)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from models.flow_matching import FlowMatching
from models.latent_flow_matching import DirectedLatentFlowModel, LatentFlowMatcher
from preprocess_beat import RAW_DIR
from runner import build_models
from tools.eval_long_rollout_60s import N_FRAMES, N_WINDOWS, START_FRAME, prepare_60s_val_data
from tools.prepare_demo_and_blind_review import parse_bvh_source_rig
from tools.train_latent_fm import load_vae

BLENDER_EXE = Path("F:/steam/steamapps/common/Blender/blender.exe")
BLEND_FILE = Path("assets/face_models/microsoft_rocketbox_female_adult_01_arkit/rocketbox_arkit_clean_clay.blend")
EEVEE_SCRIPT = Path("tools/blender_eevee_rocketbox.py")
WORK_ROOT = Path("logs/c010_rocketbox_60s_compare")
OUT_VID_DIR = Path("bvh_output/latent_fm_phase3_best/rocketbox_60s_videos")
SEED = 144123

# Indices inside val60s_conditions_and_gt.npz: [0=Wayne, 1=Scott, 2=Solomon, 3=Lawrence]
SELECTED_CLIPS = [
    (1, "2", "Scott", "2_scott_0_8_8"),
    (3, "4", "Lawrence", "4_lawrence_0_8_8"),
    (0, "1", "Wayne", "1_wayne_0_8_8"),
]

VARIANTS = [
    ("gt", "Ground Truth (Human)", (235, 238, 245)),
    ("fm_e9", "FM E9 (Raw, Jittery)", (255, 115, 115)),
    ("lfm_v3c", "Ours: LFM v3c (2x, 8/8)", (110, 215, 255)),
    ("lfm_v4d4", "Ours: LFM v4d4 (4x, Best)", (125, 240, 155)),
]


def load_font(size: int):
    for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


@torch.no_grad()
def run_or_load_60s_predictions(data: Dict, device: torch.device) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Run (or load cached) 60s predictions for 3 selected clips x seed 144123."""
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    cache_p = WORK_ROOT / "pred_60s_s144123_3clips.npz"
    idxs = [c[0] for c in SELECTED_CLIPS]

    if cache_p.exists():
        print(f"[Infer] Loading cached 60s predictions from {cache_p}")
        d = np.load(cache_p)
        return {
            "gt": (d["gt_aa"], d["gt_face"]),
            "fm_e9": (d["e9_aa"], d["e9_face"]),
            "lfm_v3c": (d["v3c_aa"], d["v3c_face"]),
            "lfm_v4d4": (d["v4d4_aa"], d["v4d4_face"]),
        }

    gt_aa = data["gt_aa"][idxs]          # [3, 900, 141]
    gt_face = data["gt_face"][idxs]      # [3, 900, 51]
    mel_sub = torch.from_numpy(data["mel"][idxs]).to(device)
    hub_sub = torch.from_numpy(data["hubert"][idxs]).to(device, dtype=torch.float32)
    spk_sub = torch.from_numpy(data["speaker"][idxs]).to(device)
    B = len(idxs)

    # 1) FM E9 (RK4/25)
    t0 = time.time()
    print("[Infer] Running FM E9 (RK4/25) on 3 clips x 60s (900f, 88 windows)...")
    ck_e9 = torch.load("checkpoints/beat/beat_FM_aa_principal_v5_full_lr_control_v1/model/ckpt_e009.tar", map_location=device)
    cfg = dict(ck_e9["config"])
    cfg["fm_sample_steps"] = 25
    cfg["fm_solver"] = "rk4"
    cfg["fm_transition_blend"] = 0
    cfg["fm_rotation_speed_limit_deg"] = 0.0
    cfg["fm_rotation_smoothing_strength"] = 0.0
    opt = SimpleNamespace(**cfg)
    enc = build_models(
        opt, opt.net_dim_pose, audio_dim=opt.audio_dim,
        audio_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim,
    ).to(device)
    enc.load_state_dict(ck_e9["encoder"], strict=True)
    enc.eval()
    fm = FlowMatching(opt)

    style_b = torch.zeros(B, int(opt.style_dim), device=device)
    style_b.scatter_(1, spk_sub.unsqueeze(1), 1.0)
    len_b = torch.full((B,), 34, device=device, dtype=torch.long)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    committed = torch.zeros(B, N_FRAMES, 192, device=device)
    for k in range(N_WINDOWS):
        mk = {
            "audio_emb": mel_sub[:, k],
            "length": len_b,
            "person_id": style_b,
            "add_cond": {"pretrain_aud_feat": hub_sub[:, k]},
            "pe_type": opt.PE,
        }
        if k == 0:
            out_k = fm.sample(enc, (B, 34, 192), model_kwargs=mk, progress=False).float()
            committed[:, :30] = out_k[:, :30]
        else:
            hs = 10 * k
            gt_ctx = torch.zeros(B, 34, 192, device=device)
            gt_ctx[:, :20] = committed[:, hs : hs + 20]
            mask = torch.zeros(B, 34, 192, dtype=torch.bool, device=device)
            mask[:, :20] = True
            out_k = fm.sample_with_inpaint(
                enc, (B, 34, 192), model_kwargs=mk,
                inpaint_dict={"gt": gt_ctx, "outpainting_mask": mask}, progress=False,
            ).float()
            c0 = 10 * k + 20
            committed[:, c0 : c0 + 10] = out_k[:, 20:30]
        if (k + 1) % 22 == 0:
            print(f"  [FM_E9] window {k+1:02d}/{N_WINDOWS} ({time.time()-t0:.1f}s)", flush=True)
    seq_np = committed.cpu().numpy()
    e9_aa = (seq_np[..., :141] * data["aa_std"] + data["aa_mean"]).astype(np.float32)
    e9_face = (seq_np[..., 141:] * data["face_std"] + data["face_mean"]).astype(np.float32)
    del enc
    torch.cuda.empty_cache()

    # 2) LFM helper
    def run_lfm_one(tag: str, vae_p: str, lfm_p: str, cfg_scale: float) -> Tuple[np.ndarray, np.ndarray]:
        t1 = time.time()
        print(f"[Infer] Running {tag} on 3 clips x 60s (900f, 88 windows)...", flush=True)
        vae, _ = load_vae(Path(vae_p), device)
        ck = torch.load(lfm_p, map_location=device)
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
        ls = ck["lat_stats"]
        gm = torch.from_numpy(ls["ges_lat_mean"]).to(device)
        gs = torch.from_numpy(ls["ges_lat_std"]).to(device)
        em = torch.from_numpy(ls["exp_lat_mean"]).to(device)
        es = torch.from_numpy(ls["exp_lat_std"]).to(device)
        fm_mean = torch.from_numpy(data["face_mean"]).to(device)
        fm_std = torch.from_numpy(data["face_std"]).to(device)

        t_ges = 17 if ges_ds == 2 else 9
        t_ges_pref = 10 if ges_ds == 2 else 5
        ges_pad = (0, 0) if ges_ds == 2 else (1, 1)
        gen = torch.Generator(device=device)
        gen.manual_seed(SEED)

        c_6d = torch.zeros(B, N_FRAMES, 47 * 6, device=device)
        c_exp = torch.zeros(B, N_FRAMES, 51, device=device)
        prev_la_6d = prev_la_exp = None

        for k in range(N_WINDOWS):
            if k == 0:
                pg = mg = pe = me = None
            else:
                hs = 10 * k
                gp_mu, _, _ = vae.encode_gesture(c_6d[:, hs : hs + 20])
                ep_mu, _, _ = vae.encode_expression(c_exp[:, hs : hs + 20])
                pg = torch.zeros(B, t_ges, vae.ges_latent_dim, device=device)
                pg[:, :t_ges_pref] = (gp_mu - gm) / gs
                mg = torch.zeros(B, t_ges, 1, device=device)
                mg[:, :t_ges_pref] = 1.0
                pe = torch.zeros(B, 17, vae.exp_latent_dim, device=device)
                pe[:, :10] = (ep_mu - em) / es
                me = torch.zeros(B, 17, 1, device=device)
                me[:, :10] = 1.0

            with torch.cuda.amp.autocast(enabled=True, dtype=torch.bfloat16):
                zg, ze = matcher.sample(
                    model, (B, t_ges, vae.ges_latent_dim), (B, 17, vae.exp_latent_dim),
                    mel_sub[:, k], hub_sub[:, k], spk_sub,
                    prefix_ges=pg, mask_ges=mg, prefix_exp=pe, mask_exp=me,
                    steps=10, cfg_scale=cfg_scale, generator=gen,
                )
            d6 = vae.decode_gesture(zg.float() * gs + gm, target_len=34, pad=ges_pad)
            de = vae.decode_expression(ze.float() * es + em, target_len=34, pad=(0, 0))
            if k == 0:
                c_6d[:, :30] = d6[:, :30]
                c_exp[:, :30] = de[:, :30]
            else:
                c0 = 10 * k + 20
                n6 = d6[:, 20:30].clone()
                ne = de[:, 20:30].clone()
                tp = torch.linspace(1.0, 4.0, 4, device=device) / 5.0
                wn = (0.5 - 0.5 * torch.cos(math.pi * tp)).view(1, 4, 1)
                n6[:, :4] = (1.0 - wn) * prev_la_6d[:, :4] + wn * n6[:, :4]
                ne[:, :4] = (1.0 - wn) * prev_la_exp[:, :4] + wn * ne[:, :4]
                c_6d[:, c0 : c0 + 10] = n6
                c_exp[:, c0 : c0 + 10] = ne
            prev_la_6d = d6[:, 30:34].clone()
            prev_la_exp = de[:, 30:34].clone()

        aa_out = vae.flat_6d_to_axis_angle(c_6d).cpu().numpy().astype(np.float32)
        face_out = (c_exp * fm_std + fm_mean).cpu().numpy().astype(np.float32)
        print(f"  [{tag}] Done in {time.time()-t1:.1f}s", flush=True)
        del model, vae
        torch.cuda.empty_cache()
        return aa_out, face_out

    v3c_aa, v3c_face = run_lfm_one(
        "LFM_v3c_c155",
        "checkpoints/beat/beat_temporal_vae_v3_ds2/vae_best.pt",
        "checkpoints/beat/beat_latent_fm_v3_clean/latent_fm_best.pt",
        1.55,
    )
    v4d4_aa, v4d4_face = run_lfm_one(
        "LFM_v4d4_c135",
        "checkpoints/beat/beat_temporal_vae_v1/vae_best.pt",
        "checkpoints/beat/beat_latent_fm_v4_ds4/latent_fm_best.pt",
        1.35,
    )

    np.savez_compressed(
        cache_p,
        gt_aa=gt_aa, gt_face=gt_face,
        e9_aa=e9_aa, e9_face=e9_face,
        v3c_aa=v3c_aa, v3c_face=v3c_face,
        v4d4_aa=v4d4_aa, v4d4_face=v4d4_face,
    )
    print(f"[Infer] Saved 60s prediction cache to {cache_p}")
    return {
        "gt": (gt_aa, gt_face),
        "fm_e9": (e9_aa, e9_face),
        "lfm_v3c": (v3c_aa, v3c_face),
        "lfm_v4d4": (v4d4_aa, v4d4_face),
    }


def render_and_mux_clip(
    slot_idx: int, sid_str: str, spk_name: str, stem: str,
    preds: Dict[str, Tuple[np.ndarray, np.ndarray]],
):
    OUT_VID_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = OUT_VID_DIR / f"{stem}__60s_4way_Rocketbox_SyncedAudio.mp4"
    clip_dir = WORK_ROOT / stem
    frames_dir = clip_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    sheet_png = clip_dir / "contact_sheet_60s_4way.png"

    if out_mp4.exists() and sheet_png.exists():
        print(f"[Skip] {out_mp4.name} already exists ({out_mp4.stat().st_size/1e6:.2f} MB)")
        return

    bvh_p = Path(RAW_DIR) / sid_str / f"{stem}.bvh"
    wav_p = bvh_p.with_suffix(".wav")
    source_rig = parse_bvh_source_rig(bvh_p)

    # Build payload.json for all 4 variants x 900 frames = 3,600 poses
    poses = []
    for v_key, _, _ in VARIANTS:
        aa = preds[v_key][0][slot_idx].reshape(N_FRAMES, 47, 3)
        face = preds[v_key][1][slot_idx]
        for f_i in range(N_FRAMES):
            poses.append({
                "variant": v_key,
                "source_frame": START_FRAME + f_i,
                "seed": SEED,
                "aa": aa[f_i].tolist(),
                "face": face[f_i].tolist(),
            })

    payload = {"clip": stem, "seed": SEED, "source": source_rig, "poses": poses}
    (frames_dir / "payload.json").write_text(json.dumps(payload), encoding="utf-8")

    # Run Blender 5.3 EEVEE
    print(f"\n[Clip:{stem}] Rendering 3,600 poses (7,200 EEVEE JPEGs)...", flush=True)
    t0 = time.time()
    cmd = [
        str(BLENDER_EXE), "-b", str(BLEND_FILE), "--factory-startup", "--python-exit-code", "1",
        "-P", str(EEVEE_SCRIPT), "--", str(frames_dir),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("[EEVEE]") or line.startswith("RESULT") or "Error" in line or "Traceback" in line:
            print(" ", line, flush=True)
    if proc.returncode != 0:
        (clip_dir / "blender_eevee_error.log").write_text(proc.stdout, encoding="utf-8")
        raise RuntimeError(f"Blender EEVEE failed on {stem}, see {clip_dir / 'blender_eevee_error.log'}")
    print(f"[Clip:{stem}] EEVEE rendering finished in {time.time()-t0:.1f}s!", flush=True)

    # Stream-composite 900 frames directly into ffmpeg with 60.0s synced AAC audio
    col_w, row_h = 480, 360
    hdr_h, ftr_h = 38, 30
    W, H = col_w * 4, hdr_h + row_h * 2 + ftr_h  # 1920 x 788
    font_hdr = load_font(19)
    font_ftr = load_font(15)

    start_sec = START_FRAME / 15.0
    duration_sec = N_FRAMES / 15.0
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", "15", "-i", "-",
        "-ss", f"{start_sec:.6f}", "-t", f"{duration_sec:.6f}", "-i", str(wav_p),
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_mp4),
    ]
    ff = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # Pre-draw static header strip
    base_canvas = Image.new("RGB", (W, H), (22, 24, 30))
    draw_base = ImageDraw.Draw(base_canvas)
    for c_i, (_, title, color) in enumerate(VARIANTS):
        x0 = c_i * col_w
        draw_base.rectangle([x0, 0, x0 + col_w - 1, hdr_h - 1], fill=(28, 31, 40))
        draw_base.text((x0 + 14, 9), title, fill=color, font=font_hdr)
        if c_i > 0:
            draw_base.line([(x0, 0), (x0, H - ftr_h)], fill=(65, 72, 86), width=2)

    contact_frames = [75, 225, 375, 525, 675, 825]  # t=5s, 15s, 25s, 35s, 45s, 55s
    saved_snaps = []

    t_mux = time.time()
    for f_i in range(N_FRAMES):
        sf = START_FRAME + f_i
        canvas = base_canvas.copy()
        for c_i, (v_key, _, _) in enumerate(VARIANTS):
            x0 = c_i * col_w
            with Image.open(frames_dir / f"{v_key}_body_{sf:04d}.jpg") as im_b:
                canvas.paste(im_b, (x0, hdr_h))
            with Image.open(frames_dir / f"{v_key}_face_{sf:04d}.jpg") as im_f:
                canvas.paste(im_f, (x0, hdr_h + row_h))
        draw = ImageDraw.Draw(canvas)
        for c_i in range(1, 4):
            draw.line([(c_i * col_w, hdr_h), (c_i * col_w, hdr_h + row_h * 2)], fill=(65, 72, 86), width=2)
        draw.rectangle([0, H - ftr_h, W, H], fill=(18, 20, 26))
        win_idx = 1 if f_i < 30 else min(N_WINDOWS, 2 + (f_i - 30) // 10)
        ftr_txt = (
            f"60s Ultra-Long Rollout | Clip: {stem} ({spk_name}, seed {SEED}) | "
            f"t = {f_i/15.0:5.2f}s / 60.00s | Frame {f_i+1:03d}/900 | "
            f"Autoregressive Window {win_idx:02d}/88 (1 Cold + 87 Warm) | 15 FPS Synced Audio"
        )
        draw.text((16, H - ftr_h + 6), ftr_txt, fill=(215, 222, 235), font=font_ftr)

        ff.stdin.write(canvas.tobytes())
        if f_i in contact_frames:
            saved_snaps.append(canvas.resize((W // 2, H // 2), Image.LANCZOS))

    ff.stdin.close()
    ret = ff.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg mux failed on {stem} with exit code {ret}")

    # Save 6-row 60s contact sheet (t=5s..55s)
    sw, sh = saved_snaps[0].size
    sheet = Image.new("RGB", (sw, sh * len(saved_snaps)), (15, 17, 22))
    for i, sn in enumerate(saved_snaps):
        sheet.paste(sn, (0, i * sh))
    sheet.save(sheet_png)
    print(f"[Video] Muxed {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t_mux:.1f}s | Sheet: {sheet_png}", flush=True)

    # Copy verification json out before cleaning temporary 7,200 JPEGs to save disk space
    shutil.copy2(frames_dir / "verification_eevee.json", clip_dir / "verification_eevee.json")
    shutil.rmtree(frames_dir)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_60s_val_data(device)
    preds = run_or_load_60s_predictions(data, device)

    for slot_idx, (_, sid_str, spk_name, stem) in enumerate(SELECTED_CLIPS):
        render_and_mux_clip(slot_idx, sid_str, spk_name, stem, preds)

    print("\nALL 3x 60-SECOND 4-WAY ROCKETBOX VIDEOS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
