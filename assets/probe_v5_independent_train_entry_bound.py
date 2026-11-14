"""Bounded independent train-only v5 E4 rollout for entry-geometry replication.

Three new contiguous train chains, five windows each, RK4/50 pure inference.
No parameter updates, validation reads, checkpoint writes, or label creation.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
from math import ceil, sqrt
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import types

import lmdb
import numpy as np
import torch
import torch.nn.functional as F

import audit_v5_entry_geodesic_lower_bound as bound
# Bypass datasets/__init__.py: it imports the full audio/data stack before
# this bounded inference can even write its protocol or status.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
light_datasets = types.ModuleType("datasets")
light_datasets.__path__ = [str(ROOT / "datasets")]
sys.modules["datasets"] = light_datasets
from datasets import rotation_converter as _rotation_converter  # noqa: E402,F401
from models.flow_matching import FlowMatching
from models.transformer import UniDiffuser
from utils.window_stitching import audio_windows_are_consecutive
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint


BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "independent_train_entry_bound_v2"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
PILOT = "beat_FM_aa_principal_v5_temporalA_local_pilot_v1"
CURRENT_CODE_SHA256 = "abe758fe82b21abc45667aef834d31cc6a1cfa680376bb29950f4dc6ddf16572"
STARTS = (8000, 12000, 28000)
WINDOWS = 5
MAX_SECONDS = 240


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def code_fingerprint() -> str:
    """Exact production-code hash contract from local_v5_pilot.py."""
    h = hashlib.sha256()
    for sub in ("models", "trainers", "datasets", "utils", "options"):
        for path in sorted((ROOT / sub).rglob("*.py")):
            h.update(path.relative_to(ROOT).as_posix().encode())
            h.update(path.read_bytes())
    for name in ("runner.py", "assets/local_v5_pilot.py", "assets/train_local_v5_paired_short.py"):
        h.update(name.encode())
        h.update((ROOT / name).read_bytes())
    return h.hexdigest()


def sample_from_lmdb(transaction, index: int) -> tuple:
    raw = transaction.get(f"{index:05d}".encode("ascii"))
    if raw is None:
        raise RuntimeError(f"Missing train cache row {index}")
    sample = pickle.loads(raw)
    if len(sample) != 9 or np.asarray(sample[1]).shape != (34, 141) or np.asarray(sample[4]).shape != (34, 51):
        raise RuntimeError(f"Unexpected train cache row {index}")
    return sample


def choose_chains(transaction) -> list[dict]:
    selected = []
    for base in STARTS:
        for start in range(base, base + 51):
            rows = [sample_from_lmdb(transaction, index) for index in range(start, start + WINDOWS)]
            valid = all(
                np.array_equal(a[8], b[8])
                and np.allclose(a[1][10:], b[1][:24], atol=1e-5, rtol=0)
                and np.allclose(a[4][10:], b[4][:24], atol=1e-5, rtol=0)
                and audio_windows_are_consecutive(
                    torch.from_numpy(a[2]), torch.from_numpy(b[2]),
                    pose_stride=10, pose_fps=15, audio_fps=16000)
                for a, b in zip(rows, rows[1:])
            )
            if valid:
                selected.append({"start": start, "indices": list(range(start, start + WINDOWS)), "rows": rows})
                break
        else:
            raise RuntimeError(f"No contiguous train chain near {base}")
    return selected


def batch(chains: list[dict], offset: int, hubert_root: Path, device: torch.device):
    rows = [chain["rows"][offset] for chain in chains]
    gesture = torch.from_numpy(np.stack([row[1] for row in rows]).astype(np.float32))
    facial = torch.from_numpy(np.stack([row[4] for row in rows]).astype(np.float32))
    target = torch.cat((gesture, facial), dim=-1).to(device)
    mel = torch.from_numpy(np.stack([row[3] for row in rows]).astype(np.float32)).to(device)
    speaker = torch.from_numpy(np.stack([row[8] for row in rows]).reshape(-1)).long()
    speaker = F.one_hot(speaker, num_classes=30).float().to(device)
    features = []
    for chain in chains:
        index = chain["indices"][offset]
        raw = torch.from_numpy(np.load(hubert_root / f"{index:05d}.npy").copy()).float()
        features.append(F.interpolate(raw.T.unsqueeze(0), size=34, mode="linear",
                                      align_corners=True).squeeze(0).T)
    hubert = torch.stack(features).to(device)
    if mel.shape != (len(chains), 34, 128) or hubert.shape != (len(chains), 34, 1024):
        raise RuntimeError("Audio feature shape mismatch")
    return mel, target, speaker, {"pretrain_aud_feat": hubert}


def rolling_condition(target: torch.Tensor, previous: torch.Tensor | None) -> dict:
    context = torch.zeros_like(target)
    mask = torch.zeros_like(target, dtype=torch.bool)
    if previous is not None:
        context[:, :20] = previous[:, 10:30]
        mask[:, :20] = True
    return {"gt": context, "outpainting_mask": mask}


def stats(values: np.ndarray) -> dict:
    return {"rms_deg": bound.source.rms(values),
            "p95_deg": float(np.percentile(values, 95)),
            "max_deg": float(np.max(values))}


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)

    def save(name: str, value: dict) -> None:
        (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")

    def status(stage: str, **extra) -> None:
        record = {"stage": stage, "elapsed_seconds": time.perf_counter() - started, **extra}
        save("status.json", record)
        print(json.dumps(record), flush=True)

    protocol = {"status": "FROZEN_BEFORE_ROLLOUT", "split": "train",
        "candidate_bases": STARTS, "first_contiguous_chain_within_next_50": True,
        "chains": len(STARTS), "windows_per_chain": WINDOWS, "scored_followups_per_chain": WINDOWS - 1,
        "sampling_seeds": [700000 + index for index in range(WINDOWS)],
        "solver": "RK4/50", "postprocessing": False, "source": "v5 E4 immutable checkpoint",
        "current_code_sha256": CURRENT_CODE_SHA256,
        "source_binding": "Checkpoint original training hash differs from current source after recorded E-058 mode-state repair; current source is separately frozen and E-083 original-input physical replay must have passed. This is descriptive inference only, never training compatibility clearance.",
        "pointwise_formula": "E-086: max(0,d(pred19,GT20)-d(GT19,GT20)-5deg); descriptive >10deg counts only",
        "aggregate_formula": "E-086 conservative arm global P95+5deg lower bound allowing ceil(5% of pairs) fully uncapped",
        "stop": "Abort on checkpoint/cache/code mismatch, overlap failure, model-state change, nonfinite output, GPU unavailability, or 240s elapsed after any completed window; never train or use validation."}
    save("protocol.json", protocol)
    try:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = ROOT / "checkpoints/beat" / PILOT / "model/ckpt_e004.tar"
        audit = json.loads((BASE / "checkpoint_audit.json").read_text())
        expected = next(row["sha256"] for row in audit["files"] if row["name"] == checkpoint.name)
        current_code = code_fingerprint()
        replay = json.loads((BASE / "physical_prefix_intervention_v5/report.json").read_text())
        if (file_hash(checkpoint) != expected or current_code != CURRENT_CODE_SHA256 or
            replay["checkpoint_sha256"] != expected or
            not replay["baseline_within_v5_tolerance"] or
            replay["model_state_sha256_before"] != replay["model_state_sha256_after"]):
            raise RuntimeError("Checkpoint, frozen current source, or E-083 inference replay binding changed")
        source = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config, weights = source["config"], source["encoder"]
        del source
        gc.collect()
        validate_training_logic_checkpoint(config)
        opt = SimpleNamespace(**config)
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cuda:0"), "test", False, False
        opt.mean_pose_path = str(ROOT / "data/BEAT/beat_cache" / CACHE / "train") + "/"
        opt.train_data_path = opt.mean_pose_path
        opt.new_cache = opt.rebuild_motion_cache = False
        assert (opt.fm_prefix_frames, opt.fm_future_lookahead_frames, opt.n_poses) == (20, 4, 34)
        assert (opt.fm_solver, opt.fm_sample_steps) == ("rk4", 50)
        assert (opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg,
                opt.fm_rotation_smoothing_strength) == (0, 0, 0)
        cache_root = Path(opt.train_data_path)
        manifest = json.loads((cache_root / "bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
        if (validate_axis_angle_stats(cache_root) != config["axis_angle_stats_id"] or
            manifest["cache_id"] != config["motion_cache_ids"]["train"] or
            manifest["sample_count"] != 38468):
            raise RuntimeError("Train cache binding changed")
        hubert_root = cache_root / "aud_feat_cache/hubert_large_ls960_ft"
        hubert_manifest = json.loads((hubert_root / "manifest.json").read_text())
        if (hubert_manifest["sample_count"] != 38468 or
            hubert_manifest["source_motion_cache_id"] != manifest["cache_id"] or
            hubert_manifest["cache_version"] != 3):
            raise RuntimeError("HuBERT cache binding changed")
        environment = lmdb.open(str(cache_root / "bvh_rot_cache_len34_stride10"),
                                readonly=True, lock=False, readahead=False)
        try:
            with environment.begin(write=False) as transaction:
                if transaction.stat()["entries"] != 38468:
                    raise RuntimeError("Train cache row count changed")
                chains = choose_chains(transaction)
        finally:
            environment.close()
        old = json.loads((BASE / "generated_history_screen/protocol.json").read_text())
        old_indices = {index for chain in old["chains"]["train"] for index in chain["indices"]}
        selected = {index for chain in chains for index in chain["indices"]}
        if selected & old_indices:
            raise RuntimeError("Independent train chains overlap E-020")
        save("selection.json", {"split": "train", "cache_id": manifest["cache_id"],
            "checkpoint_sha256": expected,
            "chains": [{"start": chain["start"], "indices": chain["indices"]} for chain in chains],
            "overlap_with_e020": 0})
        status("SELECTED", selected_starts=[chain["start"] for chain in chains])
        if time.perf_counter() - started > MAX_SECONDS:
            raise TimeoutError("Budget consumed before sampling")

        torch.manual_seed(2468)
        model = UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
            no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(weights, strict=True)
        del weights
        model = model.to(opt.device).eval()
        original_model_hash = state_hash(model)
        if original_model_hash != replay["model_state_sha256_before"]:
            raise RuntimeError("Loaded model state differs from E-083 bounded replay")
        sampler = FlowMatching(opt)
        previous = None
        predictions, targets = [], []
        for offset in range(WINDOWS):
            if time.perf_counter() - started > MAX_SECONDS:
                raise TimeoutError("240s budget reached before next window")
            audio, target, speaker, add_cond = batch(chains, offset, hubert_root, opt.device)
            prefix = rolling_condition(target, previous)
            torch.manual_seed(700000 + offset)
            kwargs = {"audio_emb": audio, "person_id": speaker,
                "length": torch.full((len(chains),), 34, device=opt.device, dtype=torch.long),
                "add_cond": add_cond, "pe_type": opt.PE, "y": prefix}
            output = sampler.sample_with_inpaint(model, target.shape, kwargs,
                prefix, progress=False, device=opt.device)
            if not torch.isfinite(output).all() or output.requires_grad:
                raise RuntimeError("Nonfinite or gradient-bearing inference output")
            known = prefix["outpainting_mask"]
            torch.testing.assert_close(output[known], prefix["gt"][known], atol=0, rtol=0)
            previous = output
            predictions.append(output.cpu().numpy())
            targets.append(target.cpu().numpy())
            status("SAMPLED", windows_completed=offset + 1)
        if state_hash(model) != original_model_hash:
            raise RuntimeError("Model state changed during pure inference")
        pred = np.stack(predictions)
        gt = np.stack(targets)
        if not np.allclose(gt[:-1, :, 10:30], gt[1:, :, :20], atol=1e-5, rtol=0):
            raise RuntimeError("Target overlap failed")
        if not np.array_equal(pred[1:, :, :20], pred[:-1, :, 10:30]):
            raise RuntimeError("Generated history not exactly copied")
        np.savez_compressed(OUT / "pure_rollout.npz", prediction=pred, target=gt,
            starts=np.array([chain["start"] for chain in chains]))
        mean = np.load(cache_root / "axis_angle_mean.npy")
        std = np.maximum(np.load(cache_root / "axis_angle_std.npy"), .01)
        p_rot = bound.source.matrices(pred[..., :141].reshape(-1, 34, 141), mean, std).reshape(WINDOWS, len(chains), 34, 47, 3, 3)
        g_rot = bound.source.matrices(gt[..., :141].reshape(-1, 34, 141), mean, std).reshape(WINDOWS, len(chains), 34, 47, 3, 3)
        D = bound.distance_deg(p_rot[:-1, :, 29], g_rot[1:, :, 20]).reshape(-1, 47)
        S = bound.distance_deg(g_rot[1:, :, 19], g_rot[1:, :, 20]).reshape(-1, 47)
        L = np.maximum(0.0, D - S - 5.0)
        arm = bound.source.ARMS
        q = float(np.percentile(S[:, arm], 95) + 5.0)
        arm_bound = np.maximum(0.0, D[:, arm] - q).reshape(-1)
        exempt = ceil(.05 * len(arm_bound))
        kept = np.sort(arm_bound)[:len(arm_bound) - exempt]
        report = {"status": "INDEPENDENT_TRAIN_ROLLOUT_COMPLETE", "split": "train",
            "checkpoint_sha256": expected, "train_cache_id": manifest["cache_id"],
            "current_code_sha256": current_code,
            "model_state_unchanged": True, "e020_index_overlap": 0,
            "chains": [chain["start"] for chain in chains], "scored_followups": len(D),
            "arm_entry_prediction_to_gt": stats(D[:, arm]), "arm_entry_gt": stats(S[:, arm]),
            "pointwise_arm_bound": {"stats": stats(L[:, arm]),
                "pairs_bound_gt10": int(np.count_nonzero(L[:, arm] > 10)),
                "rows_any_arm_bound_gt10": int(np.count_nonzero(np.any(L[:, arm] > 10, axis=1))),
                "pairs": int(L[:, arm].size)},
            "global_p95_relaxation": {"q_deg": q, "uncapped_pairs": exempt,
                "necessary_arm_frame20_pose_rms_deg": sqrt(float(np.square(kept).sum()) / len(arm_bound)),
                "necessary_full_47_joint_10frame_pose_rms_deg": sqrt(float(np.square(kept).sum()) / (len(D) * 47 * 10))},
            "scope": "Three new train chains, four conditioned followups each. Descriptive replication only, not a candidate target or statistical holdout significance."}
        save("report.json", report)
        status("COMPLETE", scored_followups=len(D), pointwise_arm_pairs_bound_gt10=report["pointwise_arm_bound"]["pairs_bound_gt10"])
    except Exception as error:
        save("stop.json", {"status": "STOP", "error": repr(error),
            "elapsed_seconds": time.perf_counter() - started})
        status("STOP", error=repr(error))
        raise


if __name__ == "__main__":
    main()
