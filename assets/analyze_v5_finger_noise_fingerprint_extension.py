"""E-079: read-only finger/torso control for archived free-ODE noise fingerprints."""

import hashlib
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
STATS = ROOT / "data/BEAT/beat_cache" / CACHE / "train"
OLD = BASE / "gesture_only_ode_noise_fingerprint_full40/report.json"
OUT = BASE / "finger_noise_fingerprint_extension.json"
SEEDS = (1234, 5678)
NAMES = tuple(runpy.run_path(str(ROOT / "datasets/beat_bvh_layout.py"))[
    "CANONICAL_SPINE_NECK_141_JOINTS"])
ARM_NAMES = ("RShoulder", "RArm", "RArm1", "RHand",
             "LShoulder", "LArm", "LArm1", "LHand")
ARM = tuple(NAMES.index(name) for name in ARM_NAMES)
FINGERS = tuple(i for i, name in enumerate(NAMES)
                if "Hand" in name and name not in ("RHand", "LHand"))
TORSO = tuple(i for i in range(len(NAMES)) if i not in set(ARM + FINGERS))
GROUPS = {"arm8": ARM, "fingers36": FINGERS, "torso3": TORSO}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jerk(raw, mean, std):
    angles = (raw[20:30] * std + mean).reshape(10, 47, 3)
    matrices = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(
        10, 47, 3, 3)
    relative = np.swapaxes(matrices[:-1], -1, -2) @ matrices[1:]
    velocity = np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3))
                          .as_rotvec().reshape(9, 47, 3))
    return np.diff(velocity, n=2, axis=0)


def compare(first, second):
    a = first.reshape(-1).astype(np.float64)
    b = second.reshape(-1).astype(np.float64)
    norm_a = float(np.dot(a, a))
    norm_b = float(np.dot(b, b))
    assert norm_a > 0 and norm_b > 0
    cosine = float(np.dot(a, b) / math.sqrt(norm_a * norm_b))
    assert math.isfinite(cosine) and -1.0000001 <= cosine <= 1.0000001
    return cosine


def rms(array):
    return float(np.sqrt(np.mean(np.square(array), dtype=np.float64)))


def self_test():
    assert len(NAMES) == 47
    assert (len(ARM), len(FINGERS), len(TORSO)) == (8, 36, 3)
    assert set(ARM).isdisjoint(FINGERS)
    assert set(ARM + FINGERS + TORSO) == set(range(47))
    assert compare(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 1.0
    assert compare(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    print("finger-noise grouping and cosine tests passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    assert len(sys.argv) == 1
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    self_test()
    original = json.loads(OLD.read_text(encoding="utf-8"))
    assert original["status"] == "PAIRED_SEED_FULL40_HIGH_FREQUENCY_NOISE_FINGERPRINT"
    old_arm = next(item for item in original["aggregate"]
                   if item["group"] == "arm8" and item["coordinate"] == "so3_jerk")
    mean = np.load(STATS / "axis_angle_mean.npy", allow_pickle=False)
    std = np.maximum(np.load(STATS / "axis_angle_std.npy", allow_pickle=False), 0.01)
    assert mean.shape == std.shape == (141,)
    cases = []
    input_hashes = {}
    for offset in range(1, 6):
        folder = BASE / ("gesture_only_ode_fulltrace" if offset == 1 else
                         f"gesture_only_ode_fulltrace_o{offset}")
        source_report = folder / "report.json"
        npz = folder / "selected_states.npz"
        source = json.loads(source_report.read_text(encoding="utf-8"))
        assert source["status"] == "EIGHT_WINDOW_EXACT_REPLAY_FULL_FREE_STATE_TRACE"
        assert all(item["model_calls"] == 200 and
                   item["max_abs_replay_difference"] == 0
                   for item in source["replays"])
        input_hashes[str(offset)] = {"report": digest(source_report), "states": digest(npz)}
        with np.load(npz, allow_pickle=False) as saved:
            assert saved["selected_steps"].tolist() == [0, 15, 25, 35, 39, 45, 49]
            assert np.allclose(saved["times"], [1, .7, .5, .3, .22, .1, .02], atol=1e-6)
            target = saved["target"].copy()
            states = {seed: saved[f"state__{seed}"].copy() for seed in SEEDS}
            finals = {seed: saved[f"final__{seed}"].copy() for seed in SEEDS}
        assert target.shape == (4, 34, 192)
        assert all(states[seed].shape == (7, 4, 34, 141) and
                   finals[seed].shape == (4, 34, 141) for seed in SEEDS)
        for chain in range(4):
            gt = jerk(target[chain, :, :141], mean, std)
            for seed in SEEDS:
                other = SEEDS[1] if seed == SEEDS[0] else SEEDS[0]
                initial = jerk(states[seed][0, chain], mean, std)
                crossed = jerk(states[other][0, chain], mean, std)
                final = jerk(finals[seed][chain], mean, std)
                groups = {}
                for name, indices in GROUPS.items():
                    own = compare(initial[:, indices], final[:, indices])
                    cross = compare(crossed[:, indices], final[:, indices])
                    noise_gt = compare(initial[:, indices], gt[:, indices])
                    final_rms = rms(final[:, indices])
                    gt_rms = rms(gt[:, indices])
                    assert gt_rms > 0
                    groups[name] = {
                        "own_noise_to_final_cosine": own,
                        "cross_seed_noise_to_final_cosine": cross,
                        "own_noise_to_gt_cosine": noise_gt,
                        "final_jerk_rms": final_rms,
                        "gt_jerk_rms": gt_rms,
                        "final_to_gt_jerk_rms_ratio": final_rms / gt_rms,
                    }
                cases.append({"offset": offset, "chain": chain + 1,
                              "seed": seed, "groups": groups})
    assert len(cases) == 40
    aggregate = {}
    for name in GROUPS:
        rows = [case["groups"][name] for case in cases]
        aggregate[name] = {
            "own_noise_to_final_cosine_mean": float(np.mean([
                row["own_noise_to_final_cosine"] for row in rows])),
            "cross_seed_noise_to_final_cosine_mean": float(np.mean([
                row["cross_seed_noise_to_final_cosine"] for row in rows])),
            "own_noise_to_gt_cosine_mean": float(np.mean([
                row["own_noise_to_gt_cosine"] for row in rows])),
            "own_greater_than_cross_count": sum(
                row["own_noise_to_final_cosine"] > row["cross_seed_noise_to_final_cosine"]
                for row in rows),
            "final_jerk_rms_mean": float(np.mean([
                row["final_jerk_rms"] for row in rows])),
            "gt_jerk_rms_mean": float(np.mean([
                row["gt_jerk_rms"] for row in rows])),
            "final_to_gt_jerk_rms_ratio_median": float(np.median([
                row["final_to_gt_jerk_rms_ratio"] for row in rows])),
        }
    arm = aggregate["arm8"]
    for new, old in (("own_noise_to_final_cosine_mean", "own_noise_to_final_cosine_mean"),
                     ("final_jerk_rms_mean", "final_rms_mean"),
                     ("gt_jerk_rms_mean", "gt_rms_mean")):
        assert abs(arm[new] - old_arm[old]) <= 1e-6, (new, arm[new], old_arm[old])
    fingers = aggregate["fingers36"]
    criterion = (fingers["own_noise_to_final_cosine_mean"] >= 0.5 and
                 fingers["own_greater_than_cross_count"] >= 32)
    result = {
        "status": "ARCHIVED_FINGER_NOISE_CONTROL_ONLY",
        "script_sha256": digest(__file__),
        "reference_report_sha256": digest(OLD),
        "input_sha256": input_hashes,
        "stats_sha256": {name: digest(STATS / name) for name in
                         ("axis_angle_mean.npy", "axis_angle_std.npy")},
        "groups": {name: list(indices) for name, indices in GROUPS.items()},
        "case_count": len(cases),
        "aggregate": aggregate,
        "cases": cases,
        "finger_noise_alignment_descriptive_criterion_met": criterion,
        "limitations": [
            "Previously viewed design validation windows, not R-016 independent confirmation.",
            "Noise-output alignment is expected in a generative flow and is not causal leakage proof.",
            "A single GT is not the only plausible gesture; RMS and cosine do not prove naturalness.",
            "No model, checkpoint, training or new sampling was executed.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "aggregate": aggregate,
                      "finger_criterion": criterion}, indent=2))


if __name__ == "__main__":
    main()
