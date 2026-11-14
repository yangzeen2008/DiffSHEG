"""Frozen E4, original-RNG SO(3) prefix intervention on four exact captures.

Diagnostic only. No target future is conditioned, no model update, no release
blend/smoothing, and no validation-chain selection from observed outcomes.
"""

from __future__ import annotations

import gc
import ast
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
import types

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# FlowMatching imports a pure rotation module. Avoid datasets/__init__.py,
# which also imports the full audio/LMDB stack before any GPU work begins.
light_datasets = types.ModuleType("datasets")
light_datasets.__path__ = [str(ROOT / "datasets")]
sys.modules["datasets"] = light_datasets
from datasets import rotation_converter as _rotation_converter  # noqa: E402,F401
from models.transformer import UniDiffuser  # noqa: E402
from models.flow_matching import FlowMatching  # noqa: E402


BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CAPTURES = BASE / "exact_replay_v2"
OUT = BASE / "physical_prefix_intervention_v5"
PILOT = "beat_FM_aa_principal_v5_temporalA_local_pilot_v1"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
INDICES = (3, 5, 61, 69)
ALPHAS = (1.0, 0.0, 0.5)  # Test original replay first, then GT gesture -> halfway
CAPTURE_SHA256 = {
    3: "b45e8d56b8b99087993c86cfb54041c9611f585d14d8b1a6751a429a28acec7d",
    5: "3a7fe2624ce7c898c0a1f66f93fc11e8eadee75952e9136f7ea9fcf889f8c329",
    61: "23c5f947f3950f4ea1bb81e25a2175ff89f1dc5a90473713b9a8cea14d98669f",
    69: "cae5bd6b7c81f6b0291d3be194bb2c93f19347a0967ac66afa9bc9adae6d06ab",
}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    return value


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    return value


def tensor_digest(value) -> str:
    h = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            h.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                h.update(key.encode())
                visit(item[key])
        else:
            h.update(repr(item).encode())
    visit(value)
    return h.hexdigest()


def rng_snapshot() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "cpu": torch.get_rng_state().clone(),
            "cuda": [value.clone() for value in torch.cuda.get_rng_state_all()]}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])


def literal_names(path: Path, name: str) -> tuple:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [node.value for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(target, ast.Name) and target.id == name
                     for target in node.targets)]
    if len(nodes) != 1:
        raise ValueError(f"Missing literal {name}")
    return tuple(ast.literal_eval(nodes[0]))


JOINTS = literal_names(ROOT / "datasets/beat_bvh_layout.py", "CANONICAL_SPINE_NECK_141_JOINTS")
FACES = literal_names(ROOT / "assets/analyze_full_validation_transitions.py", "FACE_COEFFICIENTS")
ARMS = tuple(JOINTS.index(name) for name in
    ("RShoulder", "RArm", "RArm1", "RHand", "LShoulder", "LArm", "LArm1", "LHand"))
MOUTH = tuple(i for i, name in enumerate(FACES) if name.startswith(("mouth", "jaw")))
UPPER = tuple(i for i in range(51) if i not in MOUTH)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def rotations(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    aa = (raw[..., :141] * std + mean).reshape(*raw.shape[:-1], 47, 3)
    return Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix().reshape(*aa.shape[:-1], 3, 3)


def velocity(rot: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(rot[:, :-1], -1, -2) @ rot[:, 1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec()).reshape(
        *relative.shape[:-2], 3)


def score(pred: np.ndarray, target: np.ndarray, mean: np.ndarray,
          std: np.ndarray, face_std: np.ndarray) -> dict:
    p, g = rotations(pred, mean, std), rotations(target, mean, std)
    rel = np.swapaxes(g[:, 20:30], -1, -2) @ p[:, 20:30]
    error = Rotation.from_matrix(rel.reshape(-1, 3, 3)).magnitude().reshape(1, 10, 47)
    pv, gv = velocity(p), velocity(g)
    pj, gj = np.diff(pv, n=2, axis=1), np.diff(gv, n=2, axis=1)
    pe = pred[:, 20:30, 141:] * face_std
    ge = target[:, 20:30, 141:] * face_std
    return {
        "rotation_geodesic_mse_rad2": float(np.mean(np.square(error))),
        "arm_geodesic_rms_deg": rms(np.rad2deg(error[..., ARMS])),
        "arm_entry_step_rms_deg": rms(pv[:, 19, ARMS]),
        "arm_cross_boundary_jerk_rms_deg": rms(pj[:, 17:20, ARMS]),
        "arm_interior_jerk_rms_deg_per_frame3": rms(pj[:, 20:27, ARMS]),
        "gt_arm_interior_jerk_rms_deg_per_frame3": rms(gj[:, 20:27, ARMS]),
        "arm_committed_velocity_rms_deg": rms(pv[:, 20:29, ARMS]),
        "gt_arm_committed_velocity_rms_deg": rms(gv[:, 20:29, ARMS]),
        "expression_mse": float(np.mean(np.square(pe - ge))),
        "mouth_jaw_mse": float(np.mean(np.square(pe[..., MOUTH] - ge[..., MOUTH]))),
        "upper_face_mse": float(np.mean(np.square(pe[..., UPPER] - ge[..., UPPER]))),
    }


def interpolate_known_gesture(condition: dict, target: torch.Tensor, alpha: float,
                              mean: np.ndarray, std: np.ndarray) -> dict:
    """Keep rolling expression; change only masked gesture via SO(3) geodesic."""
    if alpha not in ALPHAS:
        raise ValueError(alpha)
    result = cpu_copy(condition)
    if result["gt"].shape != (1, 34, 192) or target.shape != (1, 34, 192):
        raise ValueError("Expected one captured 34x192 window")
    mask = result["outpainting_mask"]
    if not bool(mask[:, :20].all()) or bool(mask[:, 20:].any()):
        raise ValueError("Unexpected known-prefix mask")
    if alpha == 1.0:
        return result
    if alpha == 0.0:
        result["gt"][:, :20, :141] = target[:, :20, :141]
        return result
    gt_norm = target[0, :20, :141].numpy().astype(np.float64)
    pred_norm = result["gt"][0, :20, :141].numpy().astype(np.float64)
    gt_aa = (gt_norm * std + mean).reshape(-1, 3)
    pred_aa = (pred_norm * std + mean).reshape(-1, 3)
    gt_r = Rotation.from_rotvec(gt_aa)
    pred_r = Rotation.from_rotvec(pred_aa)
    relative = gt_r.inv() * pred_r
    interpolated = gt_r * Rotation.from_rotvec(alpha * relative.as_rotvec())
    normalized = ((interpolated.as_rotvec().reshape(20, 141) - mean) / std).astype(np.float32)
    result["gt"][0, :20, :141] = torch.from_numpy(normalized)
    # The midpoint is physically halfway even if an axis-angle branch changes.
    first = np.rad2deg((gt_r.inv() * interpolated).magnitude())
    whole = np.rad2deg((gt_r.inv() * pred_r).magnitude())
    if float(np.max(np.abs(first - alpha * whole))) > 1e-4:
        raise RuntimeError("SO(3) interpolation failed")
    return result


def same_rng(a: dict, b: dict) -> bool:
    return (torch.equal(a["cpu"], b["cpu"])
            and len(a["cuda"]) == len(b["cuda"])
            and all(torch.equal(x, y) for x, y in zip(a["cuda"], b["cuda"])))


def main() -> None:
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()

    def status(stage: str, **extra) -> None:
        value = {"stage": stage, "elapsed_seconds": time.perf_counter() - started, **extra}
        (OUT / "status.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
        print(json.dumps(value), flush=True)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Local GPU unavailable; no CPU fallback for original RNG replay")
        torch.set_num_threads(4)
        checkpoint_path = ROOT / "checkpoints/beat" / PILOT / "model/ckpt_e004.tar"
        audit = json.loads((BASE / "checkpoint_audit.json").read_text(encoding="utf-8"))
        expected = next(row["sha256"] for row in audit["files"] if row["name"] == checkpoint_path.name)
        if file_hash(checkpoint_path) != expected:
            raise RuntimeError("Checkpoint hash changed")
        source = torch.load(checkpoint_path, map_location="cpu")
        opt = SimpleNamespace(**source["config"])
        if (opt.n_poses, opt.fm_prefix_frames, opt.fm_future_lookahead_frames,
            opt.fm_solver, opt.fm_sample_steps, opt.fm_transition_blend,
            opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength) != (
                34, 20, 4, "rk4", 50, 0, 0, 0):
            raise RuntimeError("Captured inference contract changed")
        opt.device, opt.mode, opt.is_train = torch.device("cuda:0"), "test", False
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose,
            audio_dim=opt.audio_dim, aud_latent_dim=opt.audio_latent_dim,
            style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim,
            no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(source["encoder"], strict=True)
        del source
        gc.collect()
        model.to(opt.device).eval().requires_grad_(False)
        before = state_hash(model)
        sampler = FlowMatching(opt)
        stats_root = ROOT / "data/BEAT/beat_cache" / CACHE / "train"
        mean = np.load(stats_root / "axis_angle_mean.npy")
        std = np.maximum(np.load(stats_root / "axis_angle_std.npy"), .01)
        face_std = np.load(stats_root / "facial52/json_std.npy")
        protocol = {"status": "FROZEN_BEFORE_SAMPLING", "indices": INDICES,
            "alphas_gt_to_rolling": ALPHAS, "checkpoint_sha256": expected,
            "trusted_local_capture_sha256": CAPTURE_SHA256,
            "source_capture": str(CAPTURES), "solver": "rk4", "steps": 50,
            "known_frames": 20, "commit_frames": 10, "lookahead_frames": 4,
            "conditions": "Only known gesture rotated on SO(3); rolling expression, audio, speaker, all RNG unchanged.",
            "scoring": "Each window raw [20:30] rotation/face plus boundary and strict interior SO(3) dynamics; descriptive four selected captures, no pooled quality approval.",
            "baseline_tolerance": {"raw_normalized_max_abs": 1e-5,
                "physical_so3_max_deg": .001,
                "reason": "v4 strict bitwise replay stopped on max 4.77e-7 raw drift; physical .001 deg is the independently established E-019 export contract, not fitted to intervention results."},
            "stop": "Any baseline tolerance failure, RNG mismatch, checkpoint/state change, nonfinite output, or interpolation failure stops without promoting results."}
        (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
        status("READY")

        rows = []
        arrays = {}
        baseline_checks = []
        for index in INDICES:
            capture_path = CAPTURES / f"capture_{index:05d}.pt"
            if file_hash(capture_path) != CAPTURE_SHA256[index]:
                raise RuntimeError(f"Trusted local capture hash changed: {index}")
            # The original capture stores NumPy RNG state, which PyTorch 2.6's
            # weights-only reader cannot represent. Hash-bind this local file
            # before opting into normal pickle loading.
            capture = torch.load(capture_path, map_location="cpu", weights_only=False)
            original = capture["inputs"]
            if tensor_digest(original) != capture["input_sha256"] or capture["output_index"] != index:
                raise RuntimeError(f"Capture changed: {index}")
            target = capture["target"]
            original_digest = tensor_digest(original)
            for alpha in ALPHAS:
                condition = interpolate_known_gesture(original["inpaint_dict"], target, alpha, mean, std)
                inputs = to_device(original, opt.device)
                inputs["inpaint_dict"] = to_device(condition, opt.device)
                kwargs = {"audio_emb": inputs["audio_emb"],
                    "person_id": inputs["p_id"],
                    "length": torch.full((1,), 34, device=opt.device, dtype=torch.long),
                    "add_cond": inputs["add_cond"], "pe_type": opt.PE,
                    "y": inputs["inpaint_dict"]}
                restore_rng(capture["rng_before"])
                with torch.inference_mode():
                    output = sampler.sample_with_inpaint(model, (1, 34, 192), kwargs,
                        inputs["inpaint_dict"], progress=False, device=opt.device)
                if not torch.isfinite(output).all() or not same_rng(rng_snapshot(), capture["rng_after"]):
                    raise RuntimeError(f"Output/RNG failure: {index}, {alpha}")
                mask = condition["outpainting_mask"]
                out = output.cpu()
                torch.testing.assert_close(out[mask], condition["gt"][mask], rtol=0, atol=0)
                if alpha == 1.0:
                    delta = out - capture["output"]
                    current_rot = rotations(out.numpy(), mean, std)
                    archived_rot = rotations(capture["output"].numpy(), mean, std)
                    relative = np.swapaxes(current_rot, -1, -2) @ archived_rot
                    physical_max = float(np.rad2deg(Rotation.from_matrix(
                        relative.reshape(-1, 3, 3)).magnitude()).max())
                    check = {"output_index": index, "raw_max_abs": float(delta.abs().max()),
                        "raw_rms": rms(delta.numpy()), "physical_so3_max_deg": physical_max,
                        "bitwise_equal": bool(torch.equal(out, capture["output"]))}
                    baseline_checks.append(check)
                    status("BASELINE_CHECK", **check)
                    if check["raw_max_abs"] > 1e-5 or physical_max > .001:
                        raise RuntimeError(f"Original raw replay outside predeclared tolerance: {index}")
                np_out, np_target = out.numpy(), target.numpy()
                row = {"output_index": index, "alpha": alpha,
                    "metrics": score(np_out, np_target, mean, std, face_std),
                    "known_gesture_to_gt_rms_deg": float(np.sqrt(np.mean(np.rad2deg(
                        (Rotation.from_rotvec((condition["gt"][0,:20,:141].numpy()*std+mean).reshape(-1,3)).inv()
                         * Rotation.from_rotvec((target[0,:20,:141].numpy()*std+mean).reshape(-1,3))).magnitude())**2))) }
                rows.append(row)
                arrays[f"{index}__alpha{alpha}"] = np_out
                status("SAMPLED", output_index=index, alpha=alpha,
                       rotation_mse=row["metrics"]["rotation_geodesic_mse_rad2"],
                       arm_jerk=row["metrics"]["arm_interior_jerk_rms_deg_per_frame3"])
            arrays[f"{index}__target"] = target.numpy()
            if tensor_digest(original) != original_digest:
                raise RuntimeError(f"Source capture mutated: {index}")
        after = state_hash(model)
        if before != after or file_hash(checkpoint_path) != expected or any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Model/checkpoint changed")
        np.savez_compressed(OUT / "outputs.npz", **arrays)
        report = {"status": "DESCRIPTIVE_INTERVENTION_COMPLETE", "rows": rows,
            "model_state_sha256_before": before, "model_state_sha256_after": after,
            "checkpoint_sha256": expected, "paired_original_rng": True,
            "baseline_checks": baseline_checks,
            "baseline_within_v5_tolerance": True,
            "seconds": time.perf_counter() - started,
            "scope": "Four previously selected exact-replay captures, one seed each; interventions are oracle diagnostics, not deployable outputs or training targets."}
        (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        status("COMPLETE", calls=len(rows))
    except Exception as error:
        status("STOP", error=repr(error))
        raise


if __name__ == "__main__":
    main()
