"""E123: one frozen, inference-visible offline brow entry continuation screen."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "brow_entry_hermite_screen_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64)**2)))


def prepare() -> None:
    assert not OUT.exists(), "Do not overwrite frozen evidence"
    assert read(BASE / "brow_phase_independent_jitter_v1/completion.json")["status"] == "COMPLETE_VERIFIED_DESCRIPTIVE"
    inputs = [BASE / "causal_brow_state_screen_v1" / n for n in ("protocol.json", "rollouts.npz")]
    inputs += [BASE / "brow_state_reconstruct_v1" / n for n in ("protocol.json", "check_rollouts.npz")]
    inputs += [BASE / "brow_phase_independent_jitter_v1" / n for n in ("protocol.json", "summary.json", "completion.json")]
    source = Path(__file__)
    OUT.mkdir()
    write(OUT / "protocol.json", {
        "experiment": "E123",
        "question": "Does one fixed three-frame Hermite continuation remove entry brow jerk without transferring error or losing expression fidelity/amplitude?",
        "source_hashes": {source.relative_to(ROOT).as_posix(): digest(source)},
        "input_hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs},
        "cohorts": {"prior_fit": "E114 12 already inspected train clips", "fresh_check": "E120 4 disjoint but already inspected train clips"},
        "candidate": "For each of 15 later windows, change only new committed frames 20:22 (global boundary b,b+1,b+2). Fix x0=y[b-1], x1=y[b+3], tangent m0=y[b-1]-y[b-2], m1=y[b+4]-y[b+3]. Use cubic Hermite evaluated at s=1/4,2/4,3/4 over duration four frames. All inputs are generated and inference-visible. No GT in construction, no clipping, no per-clip selection or tunable strength. Preserve all other frames, channels and first window.",
        "metrics": "Physical brow5 on unique committed endpoints t30:179: matched GT third-difference error and absolute RMS, separately entry positions0:2, immediate post-entry3:5, untouched-late6:9, and all. Also committed position RMSE, within-window centered amplitude/GT, modified-value out-of-[0,1] count, per-clip metrics, and exact unmodified-frame identity.",
        "gate": "Go to new closed-loop inference only if both cohorts show >=10% pooled entry matched-jerk-error reduction; post-entry error rises <=5%, all-endpoint error rises <=2%, position RMSE rises <=1%; no extra out-of-range values; and amplitude-ratio distance to one does not worsen in >=9/12 prior and >=3/4 fresh clips. All conditions conjunctive. An offline pass is not deployability or quality proof.",
        "budget": {"new_model_calls": 0, "model_updates": 0, "candidate_count": 1},
        "limits": "Offline postprocessing of archived outputs only: next-window FM outputs were generated from unmodified histories, so this is not a closed-loop candidate run. Both cohorts are train-cache and already inspected; no sealed holdout. Brow5 physical coefficients are not perceptual naturalness, whole-body fidelity, lip-sync, or diversity.",
    })
    print("PREPARED E123")


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        generated, target = data["generated"], data["target"]
        mean = data["face_mean"][:5].astype(np.float64)
        std = data["face_std"][:5].astype(np.float64)
    assert generated.shape == target.shape and generated.shape[1:] == (16, 34, 192)
    np.testing.assert_allclose(generated[:, 1:, :20], generated[:, :-1, 10:30], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(target[:, 1:, :20], target[:, :-1, 10:30])
    def stitch(data: np.ndarray) -> np.ndarray:
        base = data[:, 0, :30, 141:146]
        tails = data[:, 1:, 20:30, 141:146].reshape(len(data), 150, 5)
        return np.concatenate((base, tails), axis=1).astype(np.float64) * std + mean
    return stitch(generated), stitch(target)


def apply_hermite(original: np.ndarray) -> np.ndarray:
    result = original.copy()
    for b in range(30, 180, 10):
        x0 = original[:, b-1]
        x1 = original[:, b+3]
        m0 = original[:, b-1] - original[:, b-2]
        m1 = original[:, b+4] - original[:, b+3]
        for j in (1, 2, 3):
            s = j / 4.0
            result[:, b+j-1] = ((2*s**3-3*s**2+1)*x0
                                  +(s**3-2*s**2+s)*4*m0
                                  +(-2*s**3+3*s**2)*x1
                                  +(s**3-s**2)*4*m1)
    untouched = np.ones(180, dtype=bool)
    for b in range(30, 180, 10):
        untouched[b:b+3] = False
    np.testing.assert_array_equal(result[:, untouched], original[:, untouched])
    return result


def metrics(candidate: np.ndarray, target: np.ndarray) -> dict:
    assert candidate.shape == target.shape and candidate.shape[1:] == (180, 5)
    derivative = np.diff(candidate, n=3, axis=1)[:, 27:]
    gt_derivative = np.diff(target, n=3, axis=1)[:, 27:]
    assert derivative.shape == (len(candidate), 150, 5)
    bins = {"entry": (0, 3), "post_entry": (3, 6), "late": (6, 10), "all": (0, 10)}
    out = {}
    for name, (start, end) in bins.items():
        indices = np.concatenate([np.arange(10*i+start, 10*i+end) for i in range(15)])
        out[name] = {"matched_jerk_error_rms": rms(derivative[:, indices]-gt_derivative[:, indices]),
                     "absolute_jerk_rms": rms(derivative[:, indices]),
                     "absolute_jerk_to_gt_ratio": rms(derivative[:, indices])/rms(gt_derivative[:, indices])}
    committed = candidate[:, 30:].reshape(len(candidate), 15, 10, 5)
    gt = target[:, 30:].reshape(len(candidate), 15, 10, 5)
    out["committed_brow_rmse"] = rms(committed-gt)
    out["within_window_centered_amplitude_ratio_to_gt"] = rms(committed-committed.mean(axis=2, keepdims=True))/rms(gt-gt.mean(axis=2, keepdims=True))
    out["out_of_range_count"] = int(np.count_nonzero((committed < -1e-6) | (committed > 1+1e-6)))
    return out


def judge(before: dict, after: dict) -> dict:
    return {"entry_error_change_fraction": after["entry"]["matched_jerk_error_rms"]/before["entry"]["matched_jerk_error_rms"]-1,
            "post_entry_error_change_fraction": after["post_entry"]["matched_jerk_error_rms"]/before["post_entry"]["matched_jerk_error_rms"]-1,
            "all_error_change_fraction": after["all"]["matched_jerk_error_rms"]/before["all"]["matched_jerk_error_rms"]-1,
            "position_rmse_change_fraction": after["committed_brow_rmse"]/before["committed_brow_rmse"]-1,
            "amplitude_distance_to_one_change": abs(after["within_window_centered_amplitude_ratio_to_gt"]-1)-abs(before["within_window_centered_amplitude_ratio_to_gt"]-1),
            "extra_out_of_range_count": after["out_of_range_count"]-before["out_of_range_count"]}


def run() -> None:
    protocol = read(OUT / "protocol.json")
    assert protocol["experiment"] == "E123" and not (OUT / "summary.json").exists()
    for section in ("source_hashes", "input_hashes"):
        for relative, expected in protocol[section].items():
            assert digest(ROOT / relative) == expected, relative
    cohorts = {}
    for name, archive, source in (
        ("prior_fit", BASE / "causal_brow_state_screen_v1/rollouts.npz", BASE / "causal_brow_state_screen_v1/protocol.json"),
        ("fresh_check", BASE / "brow_state_reconstruct_v1/check_rollouts.npz", BASE / "brow_state_reconstruct_v1/protocol.json")):
        original, target = load(archive)
        candidate = apply_hermite(original)
        selected = read(source)["selected_clips" if name == "prior_fit" else "selected_check_clips"]
        assert len(selected) == len(original)
        before, after = metrics(original, target), metrics(candidate, target)
        clips = []
        for i, item in enumerate(selected):
            b, a = metrics(original[i:i+1], target[i:i+1]), metrics(candidate[i:i+1], target[i:i+1])
            clips.append({"clip": item["clip"], "speaker": item["speaker"], "before": b, "after": a, "change": judge(b, a)})
        np.testing.assert_allclose(np.diff(original, n=3, axis=1)[:, 27:][:, np.arange(150)%10 >= 6],
                                   np.diff(candidate, n=3, axis=1)[:, 27:][:, np.arange(150)%10 >= 6], rtol=0, atol=0)
        cohorts[name] = {"n_clips": len(original), "before": before, "after": after,
                         "change": judge(before, after), "by_clip": clips,
                         "modified_value_rms": rms((candidate-original)[:, 30:])}
    gate = {}
    for name, cohort in cohorts.items():
        change = cohort["change"]
        gate[name] = {"entry_error_reduction_ge_10pct": change["entry_error_change_fraction"] <= -.10,
                      "post_entry_error_rise_le_5pct": change["post_entry_error_change_fraction"] <= .05,
                      "all_error_rise_le_2pct": change["all_error_change_fraction"] <= .02,
                      "position_rmse_rise_le_1pct": change["position_rmse_change_fraction"] <= .01,
                      "no_extra_out_of_range": change["extra_out_of_range_count"] <= 0,
                      "clips_amplitude_not_worse": sum(c["change"]["amplitude_distance_to_one_change"] <= 1e-12 for c in cohort["by_clip"])}
    gate["offline_admission_pass"] = (
        all(all(row[key] for key in ("entry_error_reduction_ge_10pct", "post_entry_error_rise_le_5pct",
                                     "all_error_rise_le_2pct", "position_rmse_rise_le_1pct", "no_extra_out_of_range"))
            for row in gate.values())
        and gate["prior_fit"]["clips_amplitude_not_worse"] >= 9
        and gate["fresh_check"]["clips_amplitude_not_worse"] >= 3)
    write(OUT / "summary.json", {"status": "ANALYZED_PENDING_INDEPENDENT_VERIFICATION",
                                  "cohorts": cohorts, "gate": gate,
                                  "new_model_calls": 0, "model_updates": 0,
                                  "analysis_script_sha256": digest(Path(__file__)), "limits": protocol["limits"]})
    print(json.dumps({"cohorts": {name: {"change": row["change"], "before": row["before"], "after": row["after"]}
                                   for name, row in cohorts.items()}, "gate": gate}, indent=2))


if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]]()
