"""One-call E4 identity/replay gate before the frozen E132 target screen.

Uses an already audited, non-sealed E019 capture. Does not open E132 fit/check
motion, train, or write a generated sequence.
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
import probe_v5_physical_prefix_intervention as prior

BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "continuity_target_preflight_v1"
SPLIT = BASE / "continuity_target_split_v1/protocol.json"
CANDIDATE = BASE / "continuity_target_split_v1/candidate.json"
SOURCE = BASE / "late_lr_pair_v1/protocol.json"
CAPTURE = BASE / "exact_replay_v2/capture_00003.pt"
CHECKPOINT = ROOT / "checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/model/ckpt_e004.tar"
EXPECTED = {
    "split": "df37c3bbc105b36c9211e6797700b6eed0bb825dd444734d16f77149244f712d",
    "candidate": "7e33dbf8852da2396868b85f901e15b227564942a7b2267ff3ff464b9797e6d7",
    "checkpoint": "7b10c93c4e6adb6b23324ad1a04306748db813e8dd392c724fb8b5842666a139",
    "capture": prior.CAPTURE_SHA256[3],
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(name: str, value: dict) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    protocol = {
        "status": "FROZEN_BEFORE_REPLAY",
        "source_protocol": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "capture_index": 3,
        "one_original_rng_replay_only": True,
        "raw_normalized_max_abs_tolerance": 1e-5,
        "physical_so3_max_deg_tolerance": 0.001,
        "max_wall_seconds": 300,
        "no_training_or_e132_clip_read": True,
        "expected_sha256": EXPECTED,
    }
    write("protocol.json", protocol)
    try:
        assert torch.cuda.is_available(), "GPU unavailable"
        torch.set_num_threads(4)
        for name, path in (("split", SPLIT), ("candidate", CANDIDATE),
                           ("checkpoint", CHECKPOINT), ("capture", CAPTURE)):
            assert digest(path) == EXPECTED[name], f"{name} hash mismatch"
        source = json.loads(SOURCE.read_text(encoding="utf-8"))
        source_hashes = source["source_hashes"]
        changed = [rel for rel, expected in source_hashes.items()
                   if not (ROOT / rel).is_file() or digest(ROOT / rel) != expected]
        assert not changed, f"E095 source identity changed: {changed}"
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        opt = SimpleNamespace(**checkpoint["config"])
        assert (opt.n_poses, opt.fm_prefix_frames, opt.fm_future_lookahead_frames,
                opt.fm_solver, opt.fm_sample_steps, opt.fm_transition_blend,
                opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) == (
                34, 20, 4, "rk4", 50, 0, 0, 0)
        opt.device, opt.mode, opt.is_train = torch.device("cuda:0"), "test", False
        model = prior.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
            audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim,
            no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(checkpoint["encoder"], strict=True)
        del checkpoint
        gc.collect()
        model.to(opt.device).eval().requires_grad_(False)
        before = prior.state_hash(model)
        sampler = prior.FlowMatching(opt)
        capture = torch.load(CAPTURE, map_location="cpu", weights_only=False)
        original = capture["inputs"]
        assert capture["output_index"] == 3
        assert prior.tensor_digest(original) == capture["input_sha256"]
        inputs = prior.to_device(original, opt.device)
        kwargs = {"audio_emb": inputs["audio_emb"], "person_id": inputs["p_id"],
                  "length": torch.full((1,), 34, device=opt.device, dtype=torch.long),
                  "add_cond": inputs["add_cond"], "pe_type": opt.PE,
                  "y": inputs["inpaint_dict"]}
        prior.restore_rng(capture["rng_before"])
        with torch.inference_mode():
            output = sampler.sample_with_inpaint(model, (1, 34, 192), kwargs,
                inputs["inpaint_dict"], progress=False, device=opt.device)
        assert torch.isfinite(output).all()
        assert prior.same_rng(prior.rng_snapshot(), capture["rng_after"])
        mask = original["inpaint_dict"]["outpainting_mask"]
        out = output.cpu()
        torch.testing.assert_close(out[mask], original["inpaint_dict"]["gt"][mask], rtol=0, atol=0)
        raw_max = float((out - capture["output"]).abs().max())
        stats = ROOT / "data/BEAT/beat_cache" / prior.CACHE / "train"
        mean = np.load(stats / "axis_angle_mean.npy")
        std = np.maximum(np.load(stats / "axis_angle_std.npy"), .01)
        current_rot = prior.rotations(out.numpy(), mean, std)
        archived_rot = prior.rotations(capture["output"].numpy(), mean, std)
        relative = np.swapaxes(current_rot, -1, -2) @ archived_rot
        physical_max = float(np.rad2deg(Rotation.from_matrix(
            relative.reshape(-1, 3, 3)).magnitude()).max())
        after = prior.state_hash(model)
        assert before == after and all(p.grad is None for p in model.parameters())
        assert digest(CHECKPOINT) == EXPECTED["checkpoint"]
        assert time.perf_counter() - started <= 300, "wall-time cap exceeded"
        assert raw_max <= 1e-5 and physical_max <= 0.001, "replay tolerance failed"
        report = {"status": "PASS", "source_files_matched": len(source_hashes),
                  "raw_normalized_max_abs": raw_max,
                  "physical_so3_max_deg": physical_max,
                  "rng_after_matched": True, "model_state_unchanged": True,
                  "checkpoint_unchanged": True, "optimizer_updates": 0,
                  "elapsed_seconds": time.perf_counter() - started}
        write("report.json", report)
        print(json.dumps(report), flush=True)
    except Exception as error:
        report = {"status": "STOP", "error": repr(error),
                  "elapsed_seconds": time.perf_counter() - started}
        write("report.json", report)
        print(json.dumps(report), flush=True)
        raise


if __name__ == "__main__":
    main()
