"""Render additional Rocketbox 3D Character Demo MP4s (Lawrence 94 Speech + Wayne 1_3_3 OOD Conversation)
and build a complete, ready-to-share Anonymous A/B Human Blind-Review Package.

Outputs:
  1. Labeled PPT/Defense Demo MP4s (15 FPS, Body+Face, Synced Original WAV Audio):
     - bvh_output/latent_fm_phase3_best/rocketbox_videos/4_lawrence_0_94_94__4way_Rocketbox_BodyFace_SyncedAudio.mp4
     - bvh_output/latent_fm_phase3_best/rocketbox_videos/4_lawrence_0_94_94__LFM_v3c_c155_BodyFace_SyncedAudio.mp4
     - bvh_output/latent_fm_phase3_best/rocketbox_videos/4_lawrence_0_94_94__LFM_v4d4_c135_BodyFace_SyncedAudio.mp4
     - bvh_output/latent_fm_phase3_best/rocketbox_videos/1_wayne_1_3_3_OOD_Conv__3way_Rocketbox_BodyFace_SyncedAudio.mp4
  2. Ready-to-Send Anonymous Blind-Review Package:
     - bvh_output/latent_fm_phase3_best/human_blind_review_pack/reviewer_share/blind_review.html
     - bvh_output/latent_fm_phase3_best/human_blind_review_pack/reviewer_share/videos/pair_01.mp4 .. pair_06.mp4
     - bvh_output/latent_fm_phase3_best/human_blind_review_pack/private_answer_key.json
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("F:/steam/steamapps/common/Blender/blender.exe")
BLEND_FILE = ROOT / "assets/face_models/microsoft_rocketbox_female_adult_01_arkit/rocketbox_arkit_clean_clay.blend"
COMPARE_PY = ROOT / "logs/c010_official_e9_lawrence94_persistent_render_20261115_v1/compare.py"

SCOTT93_BASE = ROOT / "logs/c010_official_e9_blind_pair_scott93_144123_20261115_v1/operator/frames"
SCOTT93_LFM = ROOT / "logs/c010_rocketbox_lfm_scott93_s144123/frames"
SCOTT93_WAV = ROOT / "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/2/2_scott_0_93_93.wav"

LAW94_BASE = ROOT / "logs/c010_official_e9_blind_pair_lawrence94_144123_20261116_v1/operator/frames"
LAW94_RUN = ROOT / "logs/c010_rocketbox_lfm_lawrence94_s144123"
LAW94_LFM = LAW94_RUN / "frames"
LAW94_WAV = ROOT / "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/4/4_lawrence_0_94_94.wav"

WAYNE_BVH = ROOT / "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/1/1_wayne_1_3_3.bvh"
WAYNE_WAV = ROOT / "data/BEAT/raw/beat_english_v0.2.1/beat_english_v0.2.1/1/1_wayne_1_3_3.wav"
WAYNE_RUN = ROOT / "logs/c010_rocketbox_lfm_wayne133_conv_s144123"
WAYNE_FRAMES = WAYNE_RUN / "frames"

OUT_VIDEO_DIR = ROOT / "bvh_output/latent_fm_phase3_best/rocketbox_videos"
BLIND_ROOT = ROOT / "bvh_output/latent_fm_phase3_best/human_blind_review_pack"


def _load_font(size: int):
    for p in ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def parse_bvh_source_rig(bvh_path: Path) -> Dict:
    """Parse BVH hierarchy into the exact payload.json `source` dict schema expected by compare.py."""
    lines = bvh_path.read_text(encoding="utf-8").splitlines()
    stack: List[int] = []
    nodes: List[Dict] = []
    ch_cursor = 0

    for ln in lines:
        s = ln.strip()
        if s == "MOTION":
            break
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            name = s.split()[1]
            parent = stack[-1] if stack else -1
            idx = len(nodes)
            nodes.append({"name": name, "parent": parent, "channels": [], "offset": [0.0, 0.0, 0.0]})
            stack.append(idx)
        elif s.startswith("End Site"):
            parent = stack[-1] if stack else -1
            idx = len(nodes)
            nodes.append({"name": f"EndSite_{idx}", "parent": parent, "channels": [], "offset": [0.0, 0.0, 0.0]})
            stack.append(idx)
        elif s.startswith("OFFSET ") and stack:
            nodes[stack[-1]]["offset"] = [float(x) for x in s.split()[1:4]]
        elif s.startswith("CHANNELS ") and stack:
            parts = s.split()
            n_ch = int(parts[1])
            ch_names = parts[2 : 2 + n_ch]
            nodes[stack[-1]]["channels"] = [[cname, ch_cursor + ci] for ci, cname in enumerate(ch_names)]
            ch_cursor += n_ch
        elif s == "}":
            stack.pop()

    joint_nodes: List[int] = []
    for ci in range(47):
        c0 = CANONICAL_SPINE_NECK_141_CHANNELS[ci * 3]
        matched = [
            ji for ji, nd in enumerate(nodes)
            if any(ch_idx == c0 for _, ch_idx in nd["channels"])
        ]
        if len(matched) != 1:
            raise RuntimeError(f"Failed mapping canonical joint {ci} (ch {c0}) in {bvh_path}")
        joint_nodes.append(matched[0])

    return {"nodes": nodes, "joint_nodes": joint_nodes}


def run_blender_optix(frames_dir: Path, run_dir: Path, expected_pngs: int, label: str) -> None:
    verif = frames_dir / "verification.json"
    if verif.exists() and len(list(frames_dir.glob("*.png"))) == expected_pngs:
        print(f"[Render:{label}] All {expected_pngs} PNGs already present; reusing.", flush=True)
        return
    if verif.exists():
        verif.unlink()

    cmd = [
        str(BLENDER), "-b", str(BLEND_FILE),
        "--factory-startup", "--python-exit-code", "1",
        "-P", str(COMPARE_PY),
        "--", str(frames_dir), "--preview",
    ]
    log_path = run_dir / "blender_optix.log"
    print(f"[Render:{label}] Launching Blender OptiX ({expected_pngs} PNGs)...", flush=True)
    t0 = time.time()
    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(20)
            done = len(list(frames_dir.glob("*.png")))
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-3)
            eta = (expected_pngs - done) / max(rate, 1e-3) if done > 0 else 0
            print(f"  [Render:{label}] {done:4d}/{expected_pngs} PNGs | elapsed={elapsed:5.0f}s | ETA={eta:5.0f}s", flush=True)
        rc = proc.wait()
    if rc != 0:
        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1500:]
        raise RuntimeError(f"Blender [{label}] failed with rc={rc}:\n{tail}")
    n_png = len(list(frames_dir.glob("*.png")))
    assert n_png == expected_pngs, f"[{label}] Expected {expected_pngs} PNGs, got {n_png}"
    print(f"[Render:{label}] Completed {n_png} PNGs in {time.time()-t0:.1f}s!", flush=True)


def mux_mp4(frame_dir: Path, wav_path: Path, start_frame: int, out_mp4: Path, crf: int = 18) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    start_sec = start_frame / 15.0
    cmd = [
        "ffmpeg", "-y",
        "-framerate", "15",
        "-i", str(frame_dir / "frame_%04d.png"),
        "-ss", f"{start_sec:.6f}", "-t", "12.0", "-i", str(wav_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    print(f"[Video] Muxed {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


def compose_labeled_grid(
    cols: List[Tuple[str, Path, str, Tuple[int, int, int]]],
    clip_label: str,
    start_frame: int,
    wav_path: Path,
    out_mp4: Path,
    contact_sheet_path: Path,
    solo_exports: Dict[str, Path] | None = None,
) -> None:
    font_title = _load_font(22)
    font_sub = _load_font(16)
    n_cols = len(cols)
    cw, ch = 480, 360
    header_h, footer_h = 44, 24
    W = cw * n_cols
    H = header_h + ch * 2 + footer_h  # 788

    tmp_grid = Path(tempfile.mkdtemp(prefix="rb_lgrid_"))
    solo_tmps = {var: Path(tempfile.mkdtemp(prefix=f"rb_{var}_")) for var in (solo_exports or {})}
    try:
        for i in range(180):
            fnum = start_frame + i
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

                if var in solo_tmps:
                    solo = Image.new("RGB", (1280, 520), (22, 24, 28))
                    sdraw = ImageDraw.Draw(solo)
                    with Image.open(fdir / f"{var}_body_{fnum:03d}.png") as ib:
                        solo.paste(ib.convert("RGB"), (0, 40))
                    with Image.open(fdir / f"{var}_face_{fnum:03d}.png") as ifc:
                        solo.paste(ifc.convert("RGB"), (640, 40))
                    sdraw.text((16, 8), f"{title} | {clip_label} | t={i/15.0:5.2f}s", fill=tcol, font=font_title)
                    solo.save(solo_tmps[var] / f"frame_{i:04d}.png")

            draw.text(
                (16, H - footer_h + 3),
                f"Clip: {clip_label} | Frame {fnum} | t = {i/15.0:5.2f}s / 12.00s | Top: Upper Body  Bottom: ARKit 51 Facial Close-Up | 15 FPS Synced Audio",
                fill=(200, 205, 215),
                font=font_sub,
            )
            canvas.save(tmp_grid / f"frame_{i:04d}.png")

        picks = [15, 65, 115, 165]
        sw = 1280
        sh = int(round(H * sw / W))
        sheet = Image.new("RGB", (sw, sh * len(picks)), (18, 18, 22))
        for r_i, fi in enumerate(picks):
            with Image.open(tmp_grid / f"frame_{fi:04d}.png") as im:
                sheet.paste(im.resize((sw, sh), Image.Resampling.LANCZOS), (0, r_i * sh))
        contact_sheet_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(contact_sheet_path)
        print(f"[Vis] Saved contact sheet: {contact_sheet_path}", flush=True)

        mux_mp4(tmp_grid, wav_path, start_frame, out_mp4)
        for var, spath in (solo_exports or {}).items():
            mux_mp4(solo_tmps[var], wav_path, start_frame, spath)
    finally:
        shutil.rmtree(tmp_grid, ignore_errors=True)
        for d in solo_tmps.values():
            shutil.rmtree(d, ignore_errors=True)


def render_lawrence94() -> None:
    base_payload = json.loads((LAW94_BASE / "payload.json").read_text(encoding="utf-8"))
    variants = [
        (
            "lfm_v3c_c155",
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v3_clean/pred_aa_cfg_1.55_blend4.npy")[0, 2],
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v3_clean/pred_face_cfg_1.55_blend4.npy")[0, 2],
        ),
        (
            "lfm_v4d4_c135",
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v4_ds4/pred_aa_cfg_1.35_blend4.npy")[0, 2],
            np.load(ROOT / "checkpoints/beat/beat_latent_fm_v4_ds4/pred_face_cfg_1.35_blend4.npy")[0, 2],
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

    LAW94_LFM.mkdir(parents=True, exist_ok=True)
    (LAW94_LFM / "payload.json").write_text(
        json.dumps({"clip": "4_lawrence_0_94_94", "seed": 144123, "source": base_payload["source"], "poses": poses}),
        encoding="utf-8",
    )
    (LAW94_LFM / "device.txt").write_text("OPTIX", encoding="utf-8")
    run_blender_optix(LAW94_LFM, LAW94_RUN, 720, "Lawrence94")

    cols = [
        ("Official DiffSHEG", LAW94_BASE, "official", (210, 210, 210)),
        ("FM E9 (Raw, Jittery)", LAW94_BASE, "e9", (255, 110, 110)),
        ("Ours: LFM v3c (2x, 8/8)", LAW94_LFM, "lfm_v3c_c155", (100, 215, 255)),
        ("Ours: LFM v4d4 (4x, Best)", LAW94_LFM, "lfm_v4d4_c135", (110, 240, 145)),
    ]
    compose_labeled_grid(
        cols,
        "4_lawrence_0_94_94 (seed 144123)",
        100,
        LAW94_WAV,
        OUT_VIDEO_DIR / "4_lawrence_0_94_94__4way_Rocketbox_BodyFace_SyncedAudio.mp4",
        LAW94_RUN / "contact_sheet_4way.png",
        solo_exports={
            "lfm_v3c_c155": OUT_VIDEO_DIR / "4_lawrence_0_94_94__LFM_v3c_c155_BodyFace_SyncedAudio.mp4",
            "lfm_v4d4_c135": OUT_VIDEO_DIR / "4_lawrence_0_94_94__LFM_v4d4_c135_BodyFace_SyncedAudio.mp4",
        },
    )


def render_wayne_ood_conversation() -> None:
    meta = json.loads((ROOT / "logs/c010_independent_test52/test52_manifest.json").read_text(encoding="utf-8"))
    w_row = next(r for r in meta if r["clip"] == "1_wayne_1_3_3")
    c_idx = int(w_row["index"])
    sf = int(w_row["start_frame"])
    source_rig = parse_bvh_source_rig(WAYNE_BVH)

    t52_dir = ROOT / "logs/c010_independent_test52"
    variants = [
        (
            "fm_e9",
            np.load(t52_dir / "pred_aa_FM_E9_rk25.npy")[0, c_idx].astype(np.float32),
            np.load(t52_dir / "pred_face_FM_E9_rk25.npy")[0, c_idx].astype(np.float32),
        ),
        (
            "lfm_v3c_c155",
            np.load(t52_dir / "pred_aa_LFM_v3c_c155.npy")[0, c_idx].astype(np.float32),
            np.load(t52_dir / "pred_face_LFM_v3c_c155.npy")[0, c_idx].astype(np.float32),
        ),
        (
            "lfm_v4d4_c135",
            np.load(t52_dir / "pred_aa_LFM_v4d4_c135.npy")[0, c_idx].astype(np.float32),
            np.load(t52_dir / "pred_face_LFM_v4d4_c135.npy")[0, c_idx].astype(np.float32),
        ),
    ]
    poses = []
    for vname, aa_180, fc_180 in variants:
        aa_47 = aa_180.reshape(180, 47, 3)
        for idx in range(180):
            poses.append({
                "variant": vname,
                "source_frame": sf + idx,
                "seed": 144123,
                "aa": aa_47[idx].tolist(),
                "face": fc_180[idx].tolist(),
            })

    WAYNE_FRAMES.mkdir(parents=True, exist_ok=True)
    (WAYNE_FRAMES / "payload.json").write_text(
        json.dumps({"clip": "1_wayne_1_3_3", "seed": 144123, "source": source_rig, "poses": poses}),
        encoding="utf-8",
    )
    (WAYNE_FRAMES / "device.txt").write_text("OPTIX", encoding="utf-8")
    run_blender_optix(WAYNE_FRAMES, WAYNE_RUN, 1080, "Wayne133_OOD_Conv")

    cols = [
        ("FM E9 (Raw, OOD Jitter)", WAYNE_FRAMES, "fm_e9", (255, 110, 110)),
        ("Ours: LFM v3c (2x, 8/8)", WAYNE_FRAMES, "lfm_v3c_c155", (100, 215, 255)),
        ("Ours: LFM v4d4 (4x, Best)", WAYNE_FRAMES, "lfm_v4d4_c135", (110, 240, 145)),
    ]
    compose_labeled_grid(
        cols,
        "1_wayne_1_3_3 [Out-of-Domain Unseen Conversation] (seed 144123)",
        sf,
        WAYNE_WAV,
        OUT_VIDEO_DIR / "1_wayne_1_3_3_OOD_Conv__3way_Rocketbox_BodyFace_SyncedAudio.mp4",
        WAYNE_RUN / "contact_sheet_3way.png",
    )


def build_anonymous_blind_review_pack() -> None:
    share_dir = BLIND_ROOT / "reviewer_share"
    vid_dir = share_dir / "videos"
    ballots_dir = BLIND_ROOT / "collected_ballots"
    vid_dir.mkdir(parents=True, exist_ok=True)
    ballots_dir.mkdir(parents=True, exist_ok=True)

    # 6 balanced A/B pairs spanning 3 speakers (Scott, Lawrence, Wayne) & both Speech + OOD Conversation
    pair_specs = [
        dict(pair_id="pair_01", clip="2_scott_0_93_93", scene="Speech", start_frame=100, wav=SCOTT93_WAV,
             ours_model="LFM_v3c_c155", ours_dir=SCOTT93_LFM, ours_var="lfm_v3c_c155",
             base_model="FM_E9", base_family="FM_E9", base_dir=SCOTT93_BASE, base_var="e9"),
        dict(pair_id="pair_02", clip="2_scott_0_93_93", scene="Speech", start_frame=100, wav=SCOTT93_WAV,
             ours_model="LFM_v4d4_c135", ours_dir=SCOTT93_LFM, ours_var="lfm_v4d4_c135",
             base_model="Official_DiffSHEG", base_family="Official", base_dir=SCOTT93_BASE, base_var="official"),
        dict(pair_id="pair_03", clip="4_lawrence_0_94_94", scene="Speech", start_frame=100, wav=LAW94_WAV,
             ours_model="LFM_v4d4_c135", ours_dir=LAW94_LFM, ours_var="lfm_v4d4_c135",
             base_model="FM_E9", base_family="FM_E9", base_dir=LAW94_BASE, base_var="e9"),
        dict(pair_id="pair_04", clip="4_lawrence_0_94_94", scene="Speech", start_frame=100, wav=LAW94_WAV,
             ours_model="LFM_v3c_c155", ours_dir=LAW94_LFM, ours_var="lfm_v3c_c155",
             base_model="Official_DiffSHEG", base_family="Official", base_dir=LAW94_BASE, base_var="official"),
        dict(pair_id="pair_05", clip="1_wayne_1_3_3", scene="OOD_Conversation", start_frame=100, wav=WAYNE_WAV,
             ours_model="LFM_v4d4_c135", ours_dir=WAYNE_FRAMES, ours_var="lfm_v4d4_c135",
             base_model="FM_E9", base_family="FM_E9", base_dir=WAYNE_FRAMES, base_var="fm_e9"),
        dict(pair_id="pair_06", clip="1_wayne_1_3_3", scene="OOD_Conversation", start_frame=100, wav=WAYNE_WAV,
             ours_model="LFM_v3c_c155", ours_dir=WAYNE_FRAMES, ours_var="lfm_v3c_c155",
             base_model="FM_E9", base_family="FM_E9", base_dir=WAYNE_FRAMES, base_var="fm_e9"),
    ]

    # Deterministic balanced side assignment: 3 pairs Ours=A, 3 pairs Ours=B
    rng = random.Random(20261128)
    sides = ["A", "A", "A", "B", "B", "B"]
    rng.shuffle(sides)

    font_h = _load_font(26)
    font_s = _load_font(16)
    cw, ch = 560, 420
    header_h, footer_h = 48, 24
    W, H = cw * 2, header_h + ch * 2 + footer_h  # 1120 x 912 (even)

    key_rows = []
    for spec, ours_side in zip(pair_specs, sides):
        if ours_side == "A":
            left = ("Model A", spec["ours_dir"], spec["ours_var"])
            right = ("Model B", spec["base_dir"], spec["base_var"])
        else:
            left = ("Model A", spec["base_dir"], spec["base_var"])
            right = ("Model B", spec["ours_dir"], spec["ours_var"])

        tmp_p = Path(tempfile.mkdtemp(prefix=f"blind_{spec['pair_id']}_"))
        try:
            for i in range(180):
                fnum = spec["start_frame"] + i
                canvas = Image.new("RGB", (W, H), (22, 24, 28))
                draw = ImageDraw.Draw(canvas)
                for c_idx, (lbl, fdir, var) in enumerate((left, right)):
                    x0 = c_idx * cw
                    with Image.open(fdir / f"{var}_body_{fnum:03d}.png") as ib:
                        canvas.paste(ib.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS), (x0, header_h))
                    with Image.open(fdir / f"{var}_face_{fnum:03d}.png") as ifc:
                        canvas.paste(ifc.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS), (x0, header_h + ch))
                    draw.rectangle([x0, 0, x0 + cw - 1, header_h - 1], fill=(32, 36, 44))
                    draw.text((x0 + cw // 2 - 54, 10), lbl, fill=(235, 240, 248), font=font_h)
                draw.line([(cw, 0), (cw, H - footer_h)], fill=(90, 95, 110), width=3)
                draw.text(
                    (16, H - footer_h + 3),
                    f"Blind Trial {spec['pair_id'].upper()} | t = {i/15.0:5.2f}s / 12.00s | Top: Upper Body  Bottom: Facial Close-Up",
                    fill=(195, 200, 210),
                    font=font_s,
                )
                canvas.save(tmp_p / f"frame_{i:04d}.png")
            mux_mp4(tmp_p, spec["wav"], spec["start_frame"], vid_dir / f"{spec['pair_id']}.mp4", crf=20)
        finally:
            shutil.rmtree(tmp_p, ignore_errors=True)

        key_rows.append({
            "pair_id": spec["pair_id"],
            "clip": spec["clip"],
            "scene": spec["scene"],
            "ours_model": spec["ours_model"],
            "baseline_model": spec["base_model"],
            "baseline_family": spec["base_family"],
            "ours_side": ours_side,
            "model_A": spec["ours_model"] if ours_side == "A" else spec["base_model"],
            "model_B": spec["base_model"] if ours_side == "A" else spec["ours_model"],
        })

    (BLIND_ROOT / "private_answer_key.json").write_text(
        json.dumps({"created": "2026-11-28", "pairs": key_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Generate standalone offline interactive HTML blind review ballot
    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>3D 数字人语音驱动动画匿名盲评问卷（约 2 分钟）</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background:#12151c; color:#e9eef7; margin:0; padding:24px; line-height:1.5; }
  .wrap { max-width: 1020px; margin: 0 auto; }
  h1 { font-size: 24px; margin-bottom: 6px; color:#fff; }
  .note { background:#1c222e; border:1px solid #2e384b; border-radius:10px; padding:14px 18px; margin-bottom:20px; font-size:14px; color:#c8d2e6; }
  .card { background:#181d27; border:1px solid #2a3345; border-radius:12px; padding:18px; margin-bottom:22px; }
  .card h2 { font-size:18px; margin:0 0 10px 0; color:#86c5ff; }
  video { width:100%; max-height:520px; background:#000; border-radius:8px; display:block; margin-bottom:14px; }
  .dim { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; padding:8px 0; border-top:1px solid #262f40; gap:10px; }
  .dim-label { font-weight:600; min-width:220px; font-size:14px; }
  .opts { display:flex; gap:6px; flex-wrap:wrap; }
  .opts button { background:#232b3a; color:#d7e0f0; border:1px solid #39465e; border-radius:6px; padding:6px 11px; cursor:pointer; font-size:13px; transition:all .15s; }
  .opts button:hover { background:#2e394e; }
  .opts button.active { background:#2a7fff; color:#fff; border-color:#5ca0ff; font-weight:600; }
  .footer { background:#1c222e; border:1px solid #2e384b; border-radius:12px; padding:18px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }
  input[type=text] { background:#11151d; color:#fff; border:1px solid #3c4a64; border-radius:6px; padding:8px 12px; font-size:14px; width:220px; }
  .submit-btn { background:#1f9d55; color:#fff; border:none; border-radius:8px; padding:10px 22px; font-size:15px; font-weight:600; cursor:pointer; }
  .submit-btn:hover { background:#25b864; }
  .status { font-size:14px; color:#9ec5ff; }
</style>
</head>
<body>
<div class="wrap">
  <h1>3D 数字人语音驱动动画匿名盲评（6 组 × 12 秒）</h1>
  <div class="note">
    请打开声音观看每组 12 秒对比视频（左侧为 <b>Model A</b>，右侧为 <b>Model B</b>；上排全身手势，下排面部口型近景）。<br/>
    每组从 3 个维度选择偏好：<b>明显偏好 A (-2)</b> / <b>略偏好 A (-1)</b> / <b>基本无差异 (0)</b> / <b>略偏好 B (+1)</b> / <b>明显偏好 B (+2)</b>。<br/>
    全部完成后点击页面底部「导出评分 JSON」，把下载的小文件发回给实验组织者即可（完全离线运行，不上传任何数据）。
  </div>
  <div id="trials"></div>
  <div class="footer">
    <div>
      <label style="font-size:14px;margin-right:8px;">评审人编号/昵称：</label>
      <input id="reviewer_id" type="text" placeholder="例如 R01 或你的名字"/>
    </div>
    <div class="status" id="prog">已完成 0 / 18 项</div>
    <button class="submit-btn" onclick="exportBallot()">导出评分 JSON</button>
  </div>
</div>
<script>
const PAIRS = ["pair_01","pair_02","pair_03","pair_04","pair_05","pair_06"];
const DIMS = [
  ["smoothness", "1. 手势流畅度与无抖动（是否卡顿/高频颤抖）"],
  ["naturalness", "2. 动作与表情自然度（舒展、协调、像真人说话）"],
  ["lipsync", "3. 音唇同步与节奏匹配（口型和手势是否贴合语音）"]
];
const CHOICES = [[-2,"明显偏好 A"],[-1,"略偏好 A"],[0,"差不多"],[1,"略偏好 B"],[2,"明显偏好 B"]];
const state = {};

function render() {
  const host = document.getElementById("trials");
  PAIRS.forEach((pid, idx) => {
    state[pid] = {};
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<h2>第 ${idx+1} / ${PAIRS.length} 组（${pid.toUpperCase()}）</h2>
      <video controls preload="metadata" src="videos/${pid}.mp4"></video>`;
    DIMS.forEach(([dk, dl]) => {
      const row = document.createElement("div");
      row.className = "dim";
      const lbl = document.createElement("div");
      lbl.className = "dim-label";
      lbl.textContent = dl;
      const opts = document.createElement("div");
      opts.className = "opts";
      CHOICES.forEach(([val, txt]) => {
        const b = document.createElement("button");
        b.textContent = txt;
        b.onclick = () => {
          state[pid][dk] = val;
          Array.from(opts.children).forEach(x => x.classList.remove("active"));
          b.classList.add("active");
          updateProg();
        };
        opts.appendChild(b);
      });
      row.appendChild(lbl);
      row.appendChild(opts);
      card.appendChild(row);
    });
    host.appendChild(card);
  });
}

function updateProg() {
  let n = 0;
  PAIRS.forEach(p => DIMS.forEach(([d]) => { if (state[p][d] !== undefined) n++; }));
  document.getElementById("prog").textContent = `已完成 ${n} / ${PAIRS.length * DIMS.length} 项`;
}

function exportBallot() {
  let missing = 0;
  PAIRS.forEach(p => DIMS.forEach(([d]) => { if (state[p][d] === undefined) missing++; }));
  if (missing > 0) {
    alert(`还有 ${missing} 个评分项未选择，请先完成全部 6 组评分！`);
    return;
  }
  const rid = (document.getElementById("reviewer_id").value || "reviewer_anon").trim();
  const payload = { reviewer_id: rid, timestamp: new Date().toISOString(), ratings: state };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `ballot_${rid.replace(/[^a-zA-Z0-9_-]/g, "_")}.json`;
  a.click();
}
render();
</script>
</body>
</html>
"""
    (share_dir / "blind_review.html").write_text(html, encoding="utf-8")
    (share_dir / "README.md").write_text(
        "# 3D 数字人语音驱动动画匿名盲评说明（约 2 分钟）\n\n"
        "1. 直接双击打开本文件夹中的 `blind_review.html`（Chrome / Edge / Safari 均可，完全离线运行）。\n"
        "2. 请打开声音观看全部 6 组 12 秒对比视频（左 Model A vs 右 Model B），每组勾选 3 个偏好项。\n"
        "3. 填完后点击页面底部的「导出评分 JSON」，把下载的 `.json` 文件发回即可。\n",
        encoding="utf-8",
    )
    print(f"[BlindPack] Ready to share: {share_dir}", flush=True)
    print(f"[BlindPack] Private answer key (DO NOT share): {BLIND_ROOT / 'private_answer_key.json'}", flush=True)


def main():
    render_lawrence94()
    render_wayne_ood_conversation()
    build_anonymous_blind_review_pack()
    print("\nALL DEMO VIDEOS AND ANONYMOUS BLIND-REVIEW PACK COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
