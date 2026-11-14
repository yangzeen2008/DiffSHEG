"""E126: bounded 2x2 previous-history x current-RNG second-window probe."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import probe_v5_brow_initial_seed_transfer as e107

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
E107 = BASE / "brow_initial_seed_transfer_v1"
E125 = BASE / "brow_seed_jerk_coherence_v1"
CAPTURE = BASE / "brow_train_target_feasibility_v1"
OUT = BASE / "brow_history_rng_factorial_v1"
FIRST_SEEDS = (100925, 107001)
CURRENT_SEEDS = (100926, 126001)
MAX_SECONDS = 180
MAX_MIB = 2048


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(name: str, data: dict) -> None:
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    x, y = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x)*np.linalg.norm(y)))


def verify_inputs(protocol: dict) -> None:
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert sha(ROOT / relative) == expected, relative
    assert sha(Path(protocol["checkpoint"]["path"])) == protocol["checkpoint"]["sha256"]


def prepare() -> None:
    assert not OUT.exists(), "Preserve prior evidence"
    old = read(E107 / "protocol.json")
    assert read(E107 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    assert read(E125 / "completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    verify_inputs(old)
    assert tuple(old["seeds"][:2]) == FIRST_SEEDS and old["second_window_seed"] == CURRENT_SEEDS[0]
    sources = {**old["source_hashes"], Path(__file__).resolve().relative_to(ROOT).as_posix(): sha(Path(__file__))}
    inputs = [E107 / n for n in ("protocol.json", "predictions.npy", "completion.json")]
    inputs += [E125 / n for n in ("protocol.json", "summary.json", "completion.json")]
    inputs += [CAPTURE / "train_data.npz", BASE / "late_lr_pair_v1/config.json"]
    OUT.mkdir()
    write("protocol.json", {
        "experiment": "E126",
        "question": "At one fixed second window, do current RNG or generated 192D history changes dominate brow third-difference timing?",
        "checkpoint": old["checkpoint"],
        "source_hashes": sources,
        "input_hashes": {p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        "chains": "Four already inspected E100 train chains, same second-window audio/person/GT and original low-LR E14 checkpoint. Two previous histories are E107 first-window outputs from fixed first seeds 100925 and107001 (all192D frames10:29). Cross with current seeds100926 and126001, forming 2x2 per chain. Existing seed100926 cells must be replayed first before new current-seed cells.",
        "sampling": "Four batched RK4/50 calls, batch4, FP32 deterministic, no release/blend/clipping or postprocessing. Two exact R0 replay controls then two R1 new calls; no retry, seed search, optimizer, model update or default change. Only second-window frames20:29 scored; each cell preserves its exact own 20-frame inpaint prefix.",
        "metrics": "Physical brow5 position/GT error, within-window centered amplitude/GT, range count, and third-difference (entry3/interior7/all) RMS/error. For the 2x2 table report paired derivative differences when only history changes vs only current RNG changes, same-current-RNG/different-history cosine, same-history/different-RNG cosine, and interaction RMS. Also per-chain values; cross-cell comparisons always pair identical audio/GT.",
        "interpretation_rule": "Support current-RNG-dominated local jerk pattern only if pooled current-RNG change RMS >=1.5x history-change RMS, the pooled same-RNG-minus-same-history cosine gap >=0.25, and this cosine gap is positive in at least3/4 chains. Otherwise call the effects mixed. Neither result licenses seed selection/smoothing or explains all jitter; history factor changes all192 channels.",
        "stop": {"max_batched_calls": 4, "max_wall_seconds": MAX_SECONDS,
                 "max_cuda_allocated_mib": MAX_MIB, "min_free_cuda_gib": 4,
                 "require_exact_replays_before_new_calls": True},
        "limits": "Four old train chains, one second window, one selected alternative first seed and one predetermined current RNG. Second-window 192D history factor is not brow-only. No sealed holdout or perceptual assessment.",
    })
    write("status.json", {"stage": "PREPARED", "calls": 0})
    print("PREPARED E126", flush=True)


def run() -> None:
    started = time.perf_counter()
    protocol = read(OUT / "protocol.json")
    assert protocol["experiment"] == "E126" and not (OUT / "outputs.npy").exists()
    verify_inputs(protocol)
    calls = 0
    def status(stage: str, **extra: object) -> None:
        row = {"stage": stage, "seconds": time.perf_counter()-started, "calls": calls, **extra}
        write("status.json", row)
        print(json.dumps(row), flush=True)
    def cap() -> None:
        if time.perf_counter()-started > MAX_SECONDS:
            raise TimeoutError("E126 time cap")
        if torch.cuda.max_memory_allocated()/2**20 > MAX_MIB:
            raise RuntimeError("E126 allocated VRAM cap")
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 4*2**30
        torch.cuda.reset_peak_memory_stats()
        status("RESTORING")
        bank = dict(np.load(CAPTURE / "train_data.npz", allow_pickle=False))
        previous = np.load(E107 / "predictions.npy", allow_pickle=False)
        assert previous.shape == (5, 4, 2, 34, 192)
        histories = previous[:2, :, 0, 10:30].copy()
        assert histories.shape == (2, 4, 20, 192)
        opt = e107.r.make_options(read(BASE / "late_lr_pair_v1/config.json"), "low_lr", e107.r.BRANCHES["low_lr"])
        opt.mode = "test"
        trainer = e107.r.p.construct(opt)
        assert not hasattr(trainer, "opt_encoder")
        state = torch.load(protocol["checkpoint"]["path"], map_location="cpu", mmap=True)
        trainer.encoder.load_state_dict(state["encoder"], strict=True)
        del state
        assert e107.r.nested_hash(trainer.encoder.state_dict()) == protocol["checkpoint"]["model_sha256"]
        trainer.eval_mode()
        status("RESTORED")
        outputs = np.empty((2, 2, 4, 34, 192), dtype=np.float32)
        for rng_index, current_seed in enumerate(CURRENT_SEEDS):
            for history_index, first_seed in enumerate(FIRST_SEEDS):
                cap()
                e107.r.seed(current_seed)
                context = torch.zeros((4, 34, 192), device=opt.device)
                context[:, :20] = torch.from_numpy(histories[history_index]).to(opt.device)
                mask = torch.zeros_like(context, dtype=torch.bool)
                mask[:, :20] = True
                with torch.no_grad():
                    output = e107.sample(trainer, opt, bank, 1, context, mask)
                calls += 1
                assert output.shape == (4, 34, 192) and torch.isfinite(output).all()
                assert torch.equal(output[:, :20], context[:, :20])
                result = output.cpu().numpy()
                if rng_index == 0:
                    np.testing.assert_allclose(result, previous[history_index, :, 1], atol=1e-5, rtol=0)
                outputs[history_index, rng_index] = result
                status("REPLAYED" if rng_index == 0 else "NEW_CELL",
                       first_seed=first_seed, current_seed=current_seed)
            if rng_index == 0:
                write("replay_gate.json", {"status": "PASS_BEFORE_NEW_CALLS", "calls": calls,
                                           "max_abs_normalized_diff": float(np.max(np.abs(outputs[:, 0]-previous[:2, :, 1])))})
        assert calls == 4 and e107.r.nested_hash(trainer.encoder.state_dict()) == protocol["checkpoint"]["model_sha256"]
        verify_inputs(protocol)
        cap()
        np.save(OUT / "outputs.npy", outputs)
        write("run.json", {"status": "COMPLETE_PENDING_ANALYSIS", "batched_calls": calls,
                           "replay_calls": 2, "new_model_calls": 2, "model_updates": 0,
                           "model_unchanged": True, "outputs_sha256": sha(OUT / "outputs.npy"),
                           "wall_seconds": time.perf_counter()-started,
                           "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20})
        status("COMPLETE_PENDING_ANALYSIS")
    except Exception as error:
        status("STOPPED", error=repr(error))
        write("failure.json", {"error": repr(error), "calls": calls})
        raise


def cell_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    assert pred.shape == gt.shape and pred.shape[1:] == (34, 5)
    commit, truth = pred[:, 20:30], gt[:, 20:30]
    d = np.diff(pred, n=3, axis=1)[:, 17:27]
    dg = np.diff(gt, n=3, axis=1)[:, 17:27]
    metrics = {}
    for name, section in (("entry", slice(0, 3)), ("interior", slice(3, 10)), ("all", slice(0, 10))):
        metrics[name] = {"jerk_rms": rms(d[:, section]), "jerk_to_gt_ratio": rms(d[:, section])/rms(dg[:, section]),
                         "matched_jerk_error_rms": rms(d[:, section]-dg[:, section])}
    return {"brow_position_rmse": rms(commit-truth),
            "window_centered_amplitude_to_gt": rms(commit-commit.mean(axis=1, keepdims=True))/rms(truth-truth.mean(axis=1, keepdims=True)),
            "out_of_range_count": int(np.count_nonzero((commit < -1e-6) | (commit > 1+1e-6))),
            **metrics}


def effect_metrics(d: np.ndarray) -> dict:
    # d: history, current RNG, chain, endpoint, brow channel.
    assert d.shape[:2] == (2, 2)
    history_changes = d[1]-d[0]
    rng_changes = d[:, 1]-d[:, 0]
    interaction = d[1, 1]-d[1, 0]-d[0, 1]+d[0, 0]
    same_rng = [cosine(d[0, r], d[1, r]) for r in range(2)]
    same_history = [cosine(d[h, 0], d[h, 1]) for h in range(2)]
    return {"history_change_rms": rms(history_changes), "current_rng_change_rms": rms(rng_changes),
            "current_rng_to_history_change_ratio": rms(rng_changes)/rms(history_changes),
            "interaction_rms": rms(interaction),
            "same_rng_different_history_cosines": same_rng,
            "same_history_different_rng_cosines": same_history,
            "mean_same_rng_cosine": float(np.mean(same_rng)),
            "mean_same_history_cosine": float(np.mean(same_history)),
            "cosine_gap": float(np.mean(same_rng)-np.mean(same_history))}


def analyze() -> None:
    protocol = read(OUT / "protocol.json")
    verify_inputs(protocol)
    run_report = read(OUT / "run.json")
    assert run_report["status"] == "COMPLETE_PENDING_ANALYSIS"
    assert read(OUT / "replay_gate.json")["status"] == "PASS_BEFORE_NEW_CALLS"
    assert sha(OUT / "outputs.npy") == run_report["outputs_sha256"]
    out = np.load(OUT / "outputs.npy", allow_pickle=False)
    previous = np.load(E107 / "predictions.npy", allow_pickle=False)
    np.testing.assert_allclose(out[:, 0], previous[:2, :, 1], atol=1e-5, rtol=0)
    np.testing.assert_array_equal(out[:, :, :, :20],
                                  np.broadcast_to(previous[:2, :, 0, 10:30][:, None], (2, 2, 4, 20, 192)))
    with np.load(CAPTURE / "train_data.npz", allow_pickle=False) as bank:
        gt = bank["target"][:, 1, :, 141:146].astype(np.float64)*bank["face_std"][:5]+bank["face_mean"][:5]
        mean, std = bank["face_mean"][:5], bank["face_std"][:5]
    physical = out[..., 141:146].astype(np.float64)*std+mean
    d = np.diff(physical, n=3, axis=3)[..., 17:27, :]
    assert d.shape == (2, 2, 4, 10, 5)
    cells = [[cell_metrics(physical[h, r], gt) for r in range(2)] for h in range(2)]
    by_chain = [{"chain": ci,
                 "derivative_effects": effect_metrics(d[:, :, ci:ci+1]),
                 "cells": [[cell_metrics(physical[h, r, ci:ci+1], gt[ci:ci+1]) for r in range(2)] for h in range(2)]}
                for ci in range(4)]
    effect = effect_metrics(d)
    gt_d = np.diff(gt, n=3, axis=1)[:, 17:27]
    checks = {"pooled_rng_dominance_ratio_ge_1p5": effect["current_rng_to_history_change_ratio"] >= 1.5,
              "pooled_cosine_gap_ge_0p25": effect["cosine_gap"] >= .25,
              "chains_positive_cosine_gap": sum(row["derivative_effects"]["cosine_gap"] > 0 for row in by_chain)}
    checks["local_rng_dominance_supported"] = (checks["pooled_rng_dominance_ratio_ge_1p5"]
                                               and checks["pooled_cosine_gap_ge_0p25"]
                                               and checks["chains_positive_cosine_gap"] >= 3)
    write("summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                           "first_seeds": FIRST_SEEDS, "current_seeds": CURRENT_SEEDS,
                           "pooled_cells": cells, "pooled_derivative_effects": effect,
                           "by_chain": by_chain, "gt_jerk_rms": rms(gt_d),
                           "interpretation_checks": checks,
                           "new_model_calls": 2, "replay_calls": 2, "model_updates": 0,
                           "analysis_script_sha256": sha(Path(__file__)), "limits": protocol["limits"]})
    print(json.dumps({"pooled_derivative_effects": effect, "checks": checks,
                      "pooled_cells": cells}, indent=2), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "analyze": analyze}[sys.argv[1]]()
