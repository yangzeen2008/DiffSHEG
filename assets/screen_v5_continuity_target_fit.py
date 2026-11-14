"""E132 frozen fit-only offline target screen; zero optimizer updates.

Read only the four reserved train fit clips. A failed gate leaves the four
reserved check clips unopened and does not modify the FM model.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import lmdb
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets"))
import preflight_v5_continuity_target as preflight
import probe_v5_independent_train_entry_bound as rollout
import probe_v5_physical_prefix_intervention as prior

BASE = preflight.BASE
OUT = BASE / "continuity_target_fit_v1"
CACHE = ROOT / "data/BEAT/beat_cache" / rollout.CACHE / "train"
ARMS = np.array(prior.ARMS)
FINGERS = np.array([i for i, name in enumerate(prior.JOINTS)
                    if name.startswith(("LHand", "RHand")) and name not in ("LHand", "RHand")])
T = 14.0
M = np.array([[T**3, T**4, T**5],
              [3*T**2, 4*T**3, 5*T**4],
              [6*T, 12*T**2, 20*T**3]], dtype=np.float64)


def write(name: str, value: dict) -> None:
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def rms(value: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(value), dtype=np.float64)))


def rotvec(matrix: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*matrix.shape[:-2], 3)


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.linalg.norm(rotvec(a @ np.swapaxes(b, -1, -2)), axis=-1))


def quintic(history: np.ndarray) -> tuple[np.ndarray, dict]:
    """history is e17,e18,e19; return e20..e33 and constraint residuals."""
    e17, e18, e19 = history[:, 0], history[:, 1], history[:, 2]
    d1 = e19 - e18
    d2 = e19 - 2*e18 + e17
    a0, a1, a2 = e19, d1, d2/2
    rhs = np.stack((-a0 - a1*T - a2*T*T,
                    -a1 - 2*a2*T, -2*a2), axis=0)
    a3, a4, a5 = np.linalg.solve(M, rhs.reshape(3, -1)).reshape(3, *a0.shape)
    s = np.arange(1, 15, dtype=np.float64).reshape(1, 14, *([1] * (a0.ndim-1)))
    value = (a0[:, None] + a1[:, None]*s + a2[:, None]*s**2 +
             a3[:, None]*s**3 + a4[:, None]*s**4 + a5[:, None]*s**5)
    terminal_d1 = a1 + 2*a2*T + 3*a3*T*T + 4*a4*T**3 + 5*a5*T**4
    terminal_d2 = 2*a2 + 6*a3*T + 12*a4*T*T + 20*a5*T**3
    checks = {"at_0": 0.0, "d1_at_0": 0.0, "d2_at_0": 0.0,
              "at_14": float(np.max(np.abs(value[:, -1]))),
              "d1_at_14": float(np.max(np.abs(terminal_d1))),
              "d2_at_14": float(np.max(np.abs(terminal_d2)))}
    return value, checks


def construct(gt_rot: np.ndarray, history_rot: np.ndarray,
              gt_face: np.ndarray, history_face: np.ndarray) -> tuple[dict, dict]:
    # Shape: [12 followups, 34 frames, 47 local joints, 3, 3].
    n = len(gt_rot)
    generated = np.array(gt_rot, copy=True)
    generated[:, :20] = history_rot[:, :20]
    face = np.array(gt_face, copy=True)
    face[:, :20] = history_face[:, :20]
    variants = {"hard_gt_splice": (generated.copy(), face.copy())}

    e0 = rotvec(history_rot[:, 19] @ np.swapaxes(gt_rot[:, 19], -1, -2))
    e_history = rotvec(history_rot[:, 17:20] @ np.swapaxes(gt_rot[:, 17:20], -1, -2))
    ef_history = history_face[:, 17:20] - gt_face[:, 17:20]
    e_future, rotation_checks = quintic(e_history)
    ef_future, face_checks = quintic(ef_history)
    factors = {
        "constant_transport_E021": np.ones(14),
        "cubic_return_E084": 1 - (3*(np.arange(1, 15)/14)**2 - 2*(np.arange(1, 15)/14)**3),
    }
    for name, weight in factors.items():
        correction = e0[:, None] * weight.reshape(1, 14, 1, 1)
        r = generated.copy()
        r[:, 20:] = Rotation.from_rotvec(correction.reshape(-1, 3)).as_matrix().reshape(n, 14, 47, 3, 3) @ gt_rot[:, 20:]
        f = face.copy()
        f[:, 20:] = gt_face[:, 20:] + (history_face[:, 19] - gt_face[:, 19])[:, None] * weight.reshape(1, 14, 1)
        variants[name] = r, f
    candidate = generated.copy()
    candidate[:, 20:] = Rotation.from_rotvec(e_future.reshape(-1, 3)).as_matrix().reshape(n, 14, 47, 3, 3) @ gt_rot[:, 20:]
    candidate_face = face.copy()
    candidate_face[:, 20:] = gt_face[:, 20:] + ef_future
    variants["quintic_candidate"] = candidate, candidate_face
    checks = {"rotation_polynomial": rotation_checks, "face_polynomial": face_checks,
              "rotation_history_exact": bool(np.array_equal(candidate[:, :20], history_rot[:, :20])),
              "face_history_exact": bool(np.array_equal(candidate_face[:, :20], history_face[:, :20])),
              "terminal_pose_max_deg": float(angle_deg(candidate[:, 33], gt_rot[:, 33]).max()),
              "terminal_face_max_abs": float(np.max(np.abs(candidate_face[:, 33] - gt_face[:, 33])))}
    return variants, checks


def metrics(rot: np.ndarray, face: np.ndarray, gt_rot: np.ndarray,
            gt_face: np.ndarray) -> dict:
    v = prior.velocity(rot)
    j = np.diff(v, n=2, axis=1)
    pose = angle_deg(rot[:, 20:30], gt_rot[:, 20:30])
    excursion = angle_deg(rot[:, 20:30, ARMS], rot[:, 20:21, ARMS])
    centered = face[:, 20:30] - np.mean(face[:, 20:30], axis=1, keepdims=True)
    return {
        "arm_entry_p95_deg": float(np.percentile(np.linalg.norm(v[:, 19, ARMS], axis=-1), 95)),
        "arm_boundary_jerk_rms_deg_frame3": rms(j[:, 17:20, ARMS]),
        "arm_interior_jerk_rms_deg_frame3": rms(j[:, 20:27, ARMS]),
        "all_joint_pose_rms_deg": rms(pose),
        "finger_pose_rms_deg": rms(pose[:, :, FINGERS]),
        "arm_excursion_rms_deg": rms(excursion),
        "face_rmse": rms(face[:, 20:30] - gt_face[:, 20:30]),
        "face_dynamic_rms": rms(centered),
        "face_outside_0_1_rate": float(np.mean((face[:, 20:30] < 0) | (face[:, 20:30] > 1))),
    }


def divide(a: float, b: float) -> float:
    return float(a / b) if b > 1e-12 else float("inf")


def evaluate(variants: dict, gt_rot: np.ndarray, gt_face: np.ndarray) -> tuple[dict, dict]:
    truths = {"pooled": metrics(gt_rot, gt_face, gt_rot, gt_face)}
    scored = {"pooled": {name: metrics(r, f, gt_rot, gt_face)
                         for name, (r, f) in variants.items()}}
    for clip in range(4):
        key = str(clip)
        selection = slice(clip*3, clip*3+3)
        truths[key] = metrics(gt_rot[selection], gt_face[selection], gt_rot[selection], gt_face[selection])
        scored[key] = {name: metrics(r[selection], f[selection], gt_rot[selection], gt_face[selection])
                       for name, (r, f) in variants.items()}
    return truths, scored


def gates(truths: dict, scored: dict, checks: dict, variants: dict) -> dict:
    c = scored["pooled"]["quintic_candidate"]
    g = truths["pooled"]
    checks_out = {
        "arm_entry_p95": c["arm_entry_p95_deg"] <= g["arm_entry_p95_deg"] + 5,
        "arm_boundary_jerk_pooled": c["arm_boundary_jerk_rms_deg_frame3"] <= 1.5*g["arm_boundary_jerk_rms_deg_frame3"],
        "arm_interior_jerk_pooled": c["arm_interior_jerk_rms_deg_frame3"] <= 1.5*g["arm_interior_jerk_rms_deg_frame3"],
        "all_joint_pose_pooled": c["all_joint_pose_rms_deg"] <= 10,
        "finger_pose_pooled": c["finger_pose_rms_deg"] <= 15,
        "arm_excursion_pooled": 0.8 <= divide(c["arm_excursion_rms_deg"], g["arm_excursion_rms_deg"]) <= 1.2,
        "face_rmse_pooled": c["face_rmse"] <= scored["pooled"]["E4_pure_output"]["face_rmse"] + 1e-12,
        "face_range": c["face_outside_0_1_rate"] <= .05,
    }
    for key in ("pooled", "0", "1", "2", "3"):
        x, t = scored[key]["quintic_candidate"], truths[key]
        old = scored[key]["E4_pure_output"]
        a = x["face_dynamic_rms"]
        b = t["face_dynamic_rms"]
        checks_out[f"face_dynamic_{key}"] = (
            a <= .012 if b < .01 else
            (0.8 <= divide(a, b) <= 1.2 and
             (key == "pooled" or abs(divide(a, b)-1) <= abs(divide(old["face_dynamic_rms"], b)-1) + 1e-12)))
    for key in ("0", "1", "2", "3"):
        x, t = scored[key]["quintic_candidate"], truths[key]
        old = scored[key]["E4_pure_output"]
        checks_out[f"arm_boundary_jerk_clip{key}"] = x["arm_boundary_jerk_rms_deg_frame3"] <= 2*t["arm_boundary_jerk_rms_deg_frame3"]
        checks_out[f"arm_interior_jerk_clip{key}"] = x["arm_interior_jerk_rms_deg_frame3"] <= 2*t["arm_interior_jerk_rms_deg_frame3"]
        checks_out[f"pose_clip{key}"] = x["all_joint_pose_rms_deg"] <= 15
        checks_out[f"arm_excursion_clip{key}"] = abs(divide(x["arm_excursion_rms_deg"], t["arm_excursion_rms_deg"])-1) <= abs(divide(old["arm_excursion_rms_deg"], t["arm_excursion_rms_deg"])-1) + 1e-12
        checks_out[f"face_rmse_clip{key}"] = x["face_rmse"] <= old["face_rmse"] + 1e-12
    checks_out["finite_and_identity"] = (
        all(np.isfinite(v).all() for pair in variants.values() for v in pair)
        and checks["rotation_history_exact"] and checks["face_history_exact"]
        and checks["terminal_pose_max_deg"] < 1e-6
        and checks["terminal_face_max_abs"] < 1e-9
        and all(value < 1e-8 for block in (checks["rotation_polynomial"], checks["face_polynomial"])
                for value in block.values()))
    return checks_out


def main() -> None:
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    write("protocol.json", {"status": "FIT_ONLY_FROZEN", "candidate_sha256": preflight.EXPECTED["candidate"],
                            "split_sha256": preflight.EXPECTED["split"],
                            "preflight": "continuity_target_preflight_v1/report.json",
                            "seed": 1234, "max_new_model_windows": 16, "max_gpu_seconds": 300,
                            "check_clips_unopened": True, "optimizer_updates": 0})
    try:
        assert preflight.digest(preflight.SPLIT) == preflight.EXPECTED["split"]
        assert preflight.digest(preflight.CANDIDATE) == preflight.EXPECTED["candidate"]
        assert preflight.digest(preflight.CHECKPOINT) == preflight.EXPECTED["checkpoint"]
        gate = json.loads((BASE / "continuity_target_preflight_v1/report.json").read_text())
        assert gate["status"] == "PASS" and gate["model_state_unchanged"]
        source_hashes = json.loads(preflight.SOURCE.read_text())["source_hashes"]
        assert all((ROOT / rel).is_file() and preflight.digest(ROOT / rel) == expected
                   for rel, expected in source_hashes.items())
        split = json.loads(preflight.SPLIT.read_text())
        fit = [row for row in split["selected_clips"] if row["split"] == "fit"]
        assert len(fit) == 4 and len({row["speaker"] for row in fit}) == 4
        assert all(len(row["window_indices"]) == 4 for row in fit)
        assert torch.cuda.is_available()
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = torch.load(preflight.CHECKPOINT, map_location="cpu", weights_only=False)
        config, weights = checkpoint["config"], checkpoint["encoder"]
        del checkpoint
        gc.collect()
        rollout.validate_training_logic_checkpoint(config)
        opt = SimpleNamespace(**config)
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cuda:0"), "test", False, False
        opt.mean_pose_path = str(CACHE) + "/"
        opt.train_data_path = opt.mean_pose_path
        opt.new_cache = opt.rebuild_motion_cache = False
        assert (opt.fm_prefix_frames, opt.fm_future_lookahead_frames, opt.n_poses,
                opt.fm_solver, opt.fm_sample_steps, opt.fm_transition_blend,
                opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) == (
                20, 4, 34, "rk4", 50, 0, 0, 0)
        manifest = json.loads((CACHE / "bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
        assert (rollout.validate_axis_angle_stats(CACHE) == config["axis_angle_stats_id"]
                and manifest["cache_id"] == config["motion_cache_ids"]["train"]
                and manifest["sample_count"] == 38468)
        hubert_root = CACHE / "aud_feat_cache/hubert_large_ls960_ft"
        hubert_manifest = json.loads((hubert_root / "manifest.json").read_text())
        assert hubert_manifest["source_motion_cache_id"] == manifest["cache_id"]
        environment = lmdb.open(str(CACHE / "bvh_rot_cache_len34_stride10"),
                                readonly=True, lock=False, readahead=False)
        try:
            with environment.begin(write=False) as tx:
                assert tx.stat()["entries"] == 38468
                chains = []
                for selection in fit:
                    rows = [rollout.sample_from_lmdb(tx, index) for index in selection["window_indices"]]
                    for a, b in zip(rows, rows[1:]):
                        assert np.array_equal(a[8], b[8])
                        assert np.allclose(a[1][10:], b[1][:24], atol=1e-5, rtol=0)
                        assert np.allclose(a[4][10:], b[4][:24], atol=1e-5, rtol=0)
                        assert rollout.audio_windows_are_consecutive(
                            torch.from_numpy(a[2]), torch.from_numpy(b[2]),
                            pose_stride=10, pose_fps=15, audio_fps=16000)
                    assert int(np.asarray(rows[0][8]).reshape(-1)[0]) == selection["speaker"]
                    chains.append({"indices": selection["window_indices"], "rows": rows})
        finally:
            environment.close()
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        model = rollout.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
            no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(weights, strict=True)
        del weights
        model = model.to(opt.device).eval().requires_grad_(False)
        model_hash = rollout.state_hash(model)
        archived_replay = json.loads((BASE / "physical_prefix_intervention_v5/report.json").read_text())
        assert (model_hash == archived_replay["model_state_sha256_before"]
                == archived_replay["model_state_sha256_after"])
        sampler = rollout.FlowMatching(opt)
        previous = None
        predictions, targets = [], []
        gpu_started = time.perf_counter()
        for offset in range(4):
            assert time.perf_counter() - gpu_started < 300, "GPU time cap reached"
            audio, target, speaker, add_cond = rollout.batch(chains, offset, hubert_root, opt.device)
            prefix = rollout.rolling_condition(target, previous)
            kwargs = {"audio_emb": audio, "person_id": speaker,
                      "length": torch.full((4,), 34, device=opt.device, dtype=torch.long),
                      "add_cond": add_cond, "pe_type": opt.PE, "y": prefix}
            with torch.inference_mode():
                output = sampler.sample_with_inpaint(model, target.shape, kwargs,
                    prefix, progress=False, device=opt.device)
            assert torch.isfinite(output).all() and not output.requires_grad
            known = prefix["outpainting_mask"]
            torch.testing.assert_close(output[known], prefix["gt"][known], atol=0, rtol=0)
            previous = output
            predictions.append(output.cpu().numpy())
            targets.append(target.cpu().numpy())
            print(json.dumps({"stage": "SAMPLED", "fit_windows_completed": (offset+1)*4}), flush=True)
        gpu_seconds = time.perf_counter() - gpu_started
        assert gpu_seconds <= 300, "GPU time cap exceeded"
        assert rollout.state_hash(model) == model_hash
        assert all(p.grad is None for p in model.parameters())
        assert preflight.digest(preflight.CHECKPOINT) == preflight.EXPECTED["checkpoint"]
        pred, gt = np.stack(predictions), np.stack(targets)
        assert np.allclose(gt[:-1, :, 10:30], gt[1:, :, :20], atol=1e-5, rtol=0)
        assert np.array_equal(pred[1:, :, :20], pred[:-1, :, 10:30])
        np.savez_compressed(OUT / "fit_rollout.npz", prediction=pred, target=gt,
                            fit_indices=np.array([row["window_indices"] for row in fit]))
        mean = np.load(CACHE / "axis_angle_mean.npy")
        std = np.maximum(np.load(CACHE / "axis_angle_std.npy"), .01)
        face_mean = np.load(CACHE / "facial52/json_mean.npy")
        face_std = np.load(CACHE / "facial52/json_std.npy")
        # Clip-major order: three continuation windows per fit source clip.
        follow_pred = pred[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
        follow_gt = gt[1:].transpose(1, 0, 2, 3).reshape(12, 34, 192)
        gt_rot = prior.rotations(follow_gt, mean, std)
        pred_rot = prior.rotations(follow_pred, mean, std)
        gt_face = follow_gt[..., 141:]*face_std + face_mean
        pred_face = follow_pred[..., 141:]*face_std + face_mean
        variants, checks = construct(gt_rot, pred_rot, gt_face, pred_face)
        variants["E4_pure_output"] = pred_rot, pred_face
        truths, scored = evaluate(variants, gt_rot, gt_face)
        decisions = gates(truths, scored, checks, variants)
        result = {"status": "FIT_PASS" if all(decisions.values()) else "FIT_FAIL_STOP",
                  "fit_clips": [{"clip": row["clip"], "speaker": row["speaker"],
                                 "window_indices": row["window_indices"]} for row in fit],
                  "continuation_windows": 12, "model_windows": 16,
                  "gpu_seconds": gpu_seconds, "optimizer_updates": 0,
                  "check_clips_opened": False, "model_state_unchanged": True,
                  "checkpoint_unchanged": True, "candidate_identity": checks,
                  "gates": decisions, "truth": truths, "variants": scored,
                  "fit_rollout_sha256": preflight.digest(OUT / "fit_rollout.npz"),
                  "elapsed_seconds": time.perf_counter() - started}
        write("report.json", result)
        print(json.dumps({"status": result["status"], "failed_gates":
                          [key for key, ok in decisions.items() if not ok],
                          "gpu_seconds": gpu_seconds}), flush=True)
    except Exception as error:
        report = {"status": "STOP", "error": repr(error),
                  "check_clips_opened": False, "optimizer_updates": 0,
                  "elapsed_seconds": time.perf_counter() - started}
        write("stop.json", report)
        print(json.dumps(report), flush=True)
        raise


if __name__ == "__main__":
    main()
