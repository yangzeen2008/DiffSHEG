"""Render Microsoft Rocketbox 3D Character Avatar videos (Body + Close-Up Face + Synced Audio).

Reuses the exact verified Blender OptiX Rocketbox pipeline (rocketbox_arkit_clean_clay.blend
+ compare.py) and existing Official/FM_E9 renders for 2_scott_0_93_93 (seed 144123),
renders LFM_v3c_c155 and LFM_v4d4_c135 (720 PNGs: body + face x 180 frames each),
and muxes:
  1. 4-way 2-row comparison MP4 (Official | FM_E9 | LFM_v3c_c155 | LFM_v4d4_c135,
     Top=Body, Bottom=Face, 15 FPS, synchronized original WAV audio)
  2. Individual dual-view (Body | Face) synced-audio MP4s for LFM_v3c_c155 & LFM_v4d4_c135
  3. contact_sheet_4way.png for immediate visual QA.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("F:/steam/steamapps/common/Blender/blender.exe")
BLEND_FILE = ROOT / "assets/face_models/microsoft_rocketbox_female_adult_01_arkit/rocketbox_arkit_clean_clay.blend"
COMPARE_PY = ROOT / "logs/c010_official_e9_lawrence94_persistent_render_20261115_v1/compare.py"

EXISTING_BASE_FRAMES = ROOT / "logs/c010_official_e9_blind_pair_scott93_144123_20261115_v1/operator/frames"
WAV_PATH = ROOT / "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.wav"

RUN_DIR = ROOT / "logs/c010_rocketbox_lfm_scott93_s144123"
FRAMES_DIR = RUN_DIR / "frames"
OUT_VIDEO_DIR = ROOT / "bvh_output/latent_fm_phase3_best/rocketbox_videos"


def build_payload() -> Path:
    base_payload = json.loads((EXISTING_BASE_FRAMES / "payload.json").read_text(encoding="utf-8"))
    source_rig = base_payload["source"]

    variants = [
        (
            "lfm_v3c_c155",
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v3_clean/pred_aa_cfg_1.55_blend4.npy")[0, 0],
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v3_clean/pred_face_cfg_1.55_blend4.npy")[0, 0],
        ),
        (
            "lfm_v4d4_c135",
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v4_ds4/pred_aa_cfg_1.35_blend4.npy")[0, 0],
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v4_ds4/pred_face_cfg_1.35_blend4.npy")[0, 0],
        ),
    ]

    poses = []
    for vname, aa_180, fc_180 in variants:
        aa_47 = aa_180.reshape(180, 47, 3)
        for idx in range(180):
            poses.append({
                "variant": vname,
                "source_frame": 100 + idx,
                "seed": 144123,
                "aa": aa_47[idx].tolist(),
                "face": fc_180[idx].tolist(),
            })

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    payload_path = FRAMES_DIR / "payload.json"
    payload_path.write_text(
        json.dumps({
            "clip": "2_scott_0_93_93",
            "seed": 144123,
            "source": source_rig,
            "poses": poses,
        }),
        encoding="utf-8",
    )
    (FRAMES_DIR / "device.txt").write_text("OPTIX", encoding="utf-8")
    print(f"[Prep] Wrote {len(poses)} pose rows (2 LFM models x 180 frames) to {payload_path}", flush=True)
    return payload_path


def run_blender_optix() -> None:
    expected_pngs = 720
    verif = FRAMES_DIR / "verification.json"
    if verif.exists() and len(list(FRAMES_DIR.glob("*.png"))) == expected_pngs:
        print(f"[Render] All {expected_pngs} PNGs already present; reusing.", flush=True)
        return

    # Clean partial verification if retrying
    if verif.exists():
        verif.unlink()

    cmd = [
        str(BLENDER), "-b", str(BLEND_FILE),
        "--factory-startup", "--python-exit-code", "1",
        "-P", str(COMPARE_PY),
        "--", str(FRAMES_DIR), "--preview",
    ]
    log_path = RUN_DIR / "blender_optix.log"
    print(f"[Render] Launching Blender OptiX GPU render (720 PNGs, RTX 4070 SUPER)...", flush=True)
    t0 = time.time()
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            done = len(list(FRAMES_DIR.glob("*.png")))
            if done > 0 and done % 60 == 0:
                pass
            time.sleep(15)
            done = len(list(FRAMES_DIR.glob("*.png")))
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-3)
            eta = (expected_pngs - done) / max(rate, 1e-3) if done > 0 else 0
            print(f"  [Render] {done:3d}/{expected_pngs} PNGs | elapsed={elapsed:5.0f}s | ETA={eta:5.0f}s", flush=True)
        rc = proc.wait()
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
        raise RuntimeError(f"Blender exited with code {rc}:\n{tail}")
    n_png = len(list(FRAMES_DIR.glob("*.png")))
    assert n_png == expected_pngs, f"Expected {expected_pngs} PNGs, got {n_png}"
    print(f"[Render] Completed {n_png} Rocketbox OptiX PNGs in {time.time()-t0:.1f}s!", flush=True)


def _load_font(size: int):
    for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def compose_and_mux_videos() -> None:
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    font_title = _load_font(22)
    font_sub = _load_font(16)

    # 1) Compose 4-way 2-row grid: Official | FM_E9 | LFM_v3c_c155 | LFM_v4d4_c135
    # Top row = Body (480x360 each), Bottom row = Face (480x360 each) -> 1920 x 780 (exact even H264 dims!)
    cols = [
        ("Official DiffSHEG", EXISTING_BASE_FRAMES, "official", (210, 210, 210)),
        ("FM E9 (Raw, Jittery)", EXISTING_BASE_FRAMES, "e9", (255, 110, 110)),
        ("Ours: LFM v3c (2x, 8/8)", FRAMES_DIR, "lfm_v3c_c155", (100, 215, 255)),
        ("Ours: LFM v4d4 (4x, Best)", FRAMES_DIR, "lfm_v4d4_c135", (110, 240, 145)),
    ]
    cw, ch = 480, 360
    header_h = 44
    footer_h = 24
    W = cw * 4          # 1920
    H = header_h + ch * 2 + footer_h  # 788 (even)

    tmp_grid = Path(tempfile.mkdtemp(prefix="rb_grid_"))
    tmp_v3 = Path(tempfile.mkdtemp(prefix="rb_v3_"))
    tmp_v4 = Path(tempfile.mkdtemp(prefix="rb_v4_"))
    try:
        for i in range(180):
            fnum = 100 + i
            canvas = Image.new("RGB", (W, H), (22, 24, 28))
            draw = ImageDraw.Draw(canvas)

            for c_idx, (title, fdir, var, tcol) in enumerate(cols):
                x0 = c_idx * cw
                with Image.open(fdir / f"{var}_body_{fnum:03d}.png") as im_b:
                    body_r = im_b.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
                with Image.open(fdir / f"{var}_face_{fnum:03d}.png") as im_f:
                    face_r = im_f.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
                canvas.paste(body_r, (x0, header_h))
                canvas.paste(face_r, (x0, header_h + ch))
                draw.rectangle([x0, 0, x0 + cw - 1, header_h - 1], fill=(30, 33, 40))
                draw.text((x0 + 14, 10), title, fill=tcol, font=font_title)
                if c_idx > 0:
                    draw.line([(x0, 0), (x0, H - footer_h)], fill=(60, 65, 75), width=2)

                # Also compose standalone full-res 1280x520 (Body | Face) for our two winners
                if var in ("lfm_v3c_c155", "lfm_v4d4_c135"):
                    solo = Image.new("RGB", (1280, 520), (22, 24, 28))
                    sdraw = ImageDraw.Draw(solo)
                    with Image.open(fdir / f"{var}_body_{fnum:03d}.png") as ib:
                        solo.paste(ib.convert("RGB"), (0, 40))
                    with Image.open(fdir / f"{var}_face_{fnum:03d}.png") as ifc:
                        solo.paste(ifc.convert("RGB"), (640, 40))
                    sdraw.text((16, 8), f"{title} | 2_scott_0_93_93 (seed 144123) | t={i/15.0:5.2f}s", fill=tcol, font=font_title)
                    (tmp_v3 if var == "lfm_v3c_c155" else tmp_v4).joinpath(f"frame_{i:04d}.png").write_bytes(b"")
                    solo.save((tmp_v3 if var == "lfm_v3c_c155" else tmp_v4) / f"frame_{i:04d}.png")

            draw.text(
                (16, H - footer_h + 3),
                f"Clip: 2_scott_0_93_93 (seed 144123) | Frame {fnum} | t = {i/15.0:5.2f}s / 12.00s | Top: Upper Body  Bottom: ARKit 51 Facial Close-Up | 15 FPS Synced Original Audio",
                fill=(200, 205, 215),
                font=font_sub,
            )
            canvas.save(tmp_grid / f"frame_{i:04d}.png")

        # Save 4-frame contact sheet for visual verification
        picks = [15, 65, 115, 165]
        sheet = Image.new("RGB", (1280, 263 * len(picks)), (18, 18, 22))
        for r_i, fi in enumerate(picks):
            with Image.open(tmp_grid / f"frame_{fi:04d}.png") as im:
                sheet.paste(im.resize((1280, 263), Image.Resampling.LANCZOS), (0, r_i * 263))
        sheet_path = RUN_DIR / "contact_sheet_4way.png"
        sheet.save(sheet_path)
        print(f"[Vis] Saved 4-way Rocketbox contact sheet: {sheet_path}", flush=True)

        # Mux all 3 MP4 videos with exact synchronized original WAV audio (frames 100..280 = 6.666667s .. 18.666667s)
        start_sec = 100.0 / 15.0
        jobs = [
            (tmp_grid, OUT_VIDEO_DIR / "2_scott_0_93_93__4way_Rocketbox_BodyFace_SyncedAudio.mp4"),
            (tmp_v3, OUT_VIDEO_DIR / "2_scott_0_93_93__LFM_v3c_c155_BodyFace_SyncedAudio.mp4"),
            (tmp_v4, OUT_VIDEO_DIR / "2_scott_0_93_93__LFM_v4d4_c135_BodyFace_SyncedAudio.mp4"),
        ]
        for fdir, out_mp4 in jobs:
            cmd = [
                "ffmpeg", "-y",
                "-framerate", "15",
                "-i", str(fdir / "frame_%04d.png"),
                "-ss", f"{start_sec:.6f}", "-t", "12.0", "-i", str(WAV_PATH),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(out_mp4),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"[Video] Rendered synced-audio Rocketbox MP4: {out_mp4} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)
    finally:
        for d in (tmp_grid, tmp_v3, tmp_v4):
            shutil.rmtree(d, ignore_errors=True)


def main():
    build_payload()
    run_blender_optix()
    compose_and_mux_videos()


if __name__ == "__main__":
    main()
