"""Read-only SO(3) high-frequency evolution of archived free ODE states."""

import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_v5_physical_motion_spectrum import axis_angle_rotations, metrics, GROUPS as ARM_GROUPS
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from utils.rotation_contract import validate_axis_angle_stats


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "gesture_only_free_ode_physical_band_evolution_v1"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
SEEDS = (1234, 5678)
TIMES = (1.0, 0.7, 0.5, 0.3, 0.22, 0.1, 0.02)
STAGES = tuple(f"t_{t:g}" for t in TIMES) + ("final", "gt")
NAMES = tuple(CANONICAL_SPINE_NECK_141_JOINTS)
GROUPS = dict(ARM_GROUPS)
GROUPS["fingers36"] = tuple(i for i, name in enumerate(NAMES)
                             if "Hand" in name and name not in ("LHand", "RHand"))
assert len(GROUPS["fingers36"]) == 36


def window_metric(normalized, mean, std, joints):
    assert normalized.shape == (10, 141) and np.isfinite(normalized).all()
    rotations = axis_angle_rotations(normalized, mean, std)
    result = metrics(rotations, joints)
    return {key: result[key] for key in (
        "velocity_component_rms_deg_per_frame",
        "jerk_component_rms_deg_per_frame3",
        "velocity_high_band_share",
        "velocity_high_band_rms_deg_per_frame")}


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    stats_id = validate_axis_angle_stats(CACHE)
    mean = np.load(CACHE / "axis_angle_mean.npy", allow_pickle=False)
    std = np.maximum(np.load(CACHE / "axis_angle_std.npy", allow_pickle=False), 0.01)
    assert mean.shape == std.shape == (141,)
    rows = []
    bindings = []
    for offset in range(1, 6):
        folder = BASE / ("gesture_only_ode_fulltrace" + ("" if offset == 1 else f"_o{offset}"))
        report_path, states_path = folder / "report.json", folder / "selected_states.npz"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["status"] == "EIGHT_WINDOW_EXACT_REPLAY_FULL_FREE_STATE_TRACE"
        assert report["postprocessing"] is False and report["training_updates"] == 0
        assert len(report["replays"]) == 2
        assert all(item["max_abs_replay_difference"] == 0 for item in report["replays"])
        bindings.append({"offset": offset,
                         "source_checkpoint_sha256": report["source_checkpoint_sha256"],
                         "candidate_weights_sha256": report["candidate_weights_sha256"],
                         "archive_sha256": hashlib.sha256(states_path.read_bytes()).hexdigest()})
        with np.load(states_path, allow_pickle=False) as archived:
            np.testing.assert_allclose(archived["times"], TIMES, rtol=0, atol=1e-6)
            np.testing.assert_array_equal(archived["selected_steps"], (0, 15, 25, 35, 39, 45, 49))
            target = archived["target"]
            assert target.shape == (4, 34, 192)
            for seed in SEEDS:
                states = archived[f"state__{seed}"]
                final = archived[f"final__{seed}"]
                assert states.shape == (7, 4, 34, 141)
                assert final.shape == (4, 34, 141)
                for chain in range(4):
                    values = {f"t_{time:g}": states[stage, chain, 20:30]
                              for stage, time in enumerate(TIMES)}
                    values["final"] = final[chain, 20:30]
                    values["gt"] = target[chain, 20:30, :141]
                    rows.append({"offset": offset, "seed": seed, "chain": chain + 1,
                                 "groups": {group: {stage: window_metric(values[stage], mean, std, joints)
                                                    for stage in STAGES}
                                            for group, joints in GROUPS.items()}})
    assert len(rows) == 40
    assert len({entry["source_checkpoint_sha256"] for entry in bindings}) == 1
    assert len({entry["candidate_weights_sha256"] for entry in bindings}) == 1
    summary = {}
    ordered = STAGES[:-1]
    for group in GROUPS:
        high_key = "velocity_high_band_rms_deg_per_frame"
        metrics_by_stage = {}
        for stage in STAGES:
            selected = [row["groups"][group][stage] for row in rows]
            metrics_by_stage[stage] = {
                key: {"mean": float(np.mean([item[key] for item in selected])),
                      "median": float(np.median([item[key] for item in selected]))}
                for key in ("velocity_component_rms_deg_per_frame",
                            "jerk_component_rms_deg_per_frame3",
                            "velocity_high_band_share", high_key)}
        final_high = np.array([row["groups"][group]["final"][high_key] for row in rows])
        gt_high = np.array([row["groups"][group]["gt"][high_key] for row in rows])
        ratios = final_high / np.maximum(gt_high, 1e-12)
        monotone = [all(row["groups"][group][later][high_key] <=
                        row["groups"][group][earlier][high_key]
                        for earlier, later in zip(ordered[:-1], ordered[1:]))
                    for row in rows]
        summary[group] = {"stages": metrics_by_stage,
                          "final_high_rms_over_gt_mean": float(np.mean(ratios)),
                          "final_high_rms_over_gt_median": float(np.median(ratios)),
                          "final_high_rms_above_gt_count": int(np.count_nonzero(final_high > gt_high)),
                          "actual_state_high_rms_monotone_count": int(sum(monotone)),
                          "final_high_rms_over_gt_by_case": ratios.tolist()}
    result = {"status": "READ_ONLY_ARCHIVED_FREE_ODE_PHYSICAL_BAND_EVOLUTION",
              "dataset": "pre-existing 5 offsets x 4 validation design chains x 2 seeds; not R-016 one-shot holdout",
              "stats_id": stats_id, "stages": STAGES,
              "commit_frames": "20:30", "velocity_samples_per_window": 9,
              "frequency_bins_hz": np.fft.rfftfreq(9, 1 / 15).tolist(),
              "high_band": ">=3 Hz; first included bin 3.333 Hz; no 0-1 Hz claim",
              "group_joint_count": {group: len(joints) for group, joints in GROUPS.items()},
              "bindings": bindings, "cases": rows, "summary": summary,
              "preregistered_descriptive_arm_gate": summary["arm8"]["final_high_rms_above_gt_count"] >= 30,
              "model_run": False, "training_updates": 0,
              "limitations": ["Intermediate states are per-window; stitching them across windows would not be a coherent autoregressive trajectory.",
                              "Nine velocities per committed segment cannot resolve nonzero 0-1 Hz frequency.",
                              "Previously inspected design chains, not independent confirmation or subjective naturalness."]}
    OUT.mkdir()
    (OUT / "report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({group: {"final_above_gt": value["final_high_rms_above_gt_count"],
                              "monotone": value["actual_state_high_rms_monotone_count"],
                              "median_final_gt": value["final_high_rms_over_gt_median"]}
                      for group, value in summary.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
