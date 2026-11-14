"""E-080: read-only seed/frequency separability on archived five-window ODE outputs."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_v5_finger_noise_fingerprint_extension as prior


ROOT = Path(__file__).resolve().parents[1]
BASE = prior.BASE
SOURCE = BASE / "finger_noise_fingerprint_extension.json"
OUT = BASE / "seed_frequency_separability.json"
SEEDS = prior.SEEDS
FPS = 15.0
SEAM = np.asarray([9, 19, 29, 39])


def velocities(raw, mean, std):
    assert raw.shape == (50, 141)
    angles = (raw * std + mean).reshape(50, 47, 3)
    matrices = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(
        50, 47, 3, 3)
    relative = np.swapaxes(matrices[:-1], -1, -2) @ matrices[1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3))
                      .as_rotvec().reshape(49, 47, 3))


def spectral_cosine(a, b):
    first = a.reshape(-1)
    second = b.reshape(-1)
    aa = float(np.vdot(first, first).real)
    bb = float(np.vdot(second, second).real)
    assert aa > 0 and bb > 0
    value = float(np.vdot(first, second).real / math.sqrt(aa * bb))
    assert math.isfinite(value) and -1.0000001 <= value <= 1.0000001
    return value


def amplitude_ratio(first, second):
    aa = float(np.vdot(first.reshape(-1), first.reshape(-1)).real)
    bb = float(np.vdot(second.reshape(-1), second.reshape(-1)).real)
    assert aa > 0 and bb > 0
    return math.sqrt(aa / bb)


def frequency_masks():
    hz = np.fft.rfftfreq(49, d=1.0 / FPS)
    masks = {
        "low_0_1_hz": (hz > 0) & (hz < 1),
        "mid_1_3_hz": (hz >= 1) & (hz < 3),
        "high_3_7_5_hz": (hz >= 3) & (hz <= FPS / 2 + 1e-9),
    }
    assert [int(mask.sum()) for mask in masks.values()] == [3, 6, 15]
    assert sum(int(mask.sum()) for mask in masks.values()) == len(hz) - 1
    return hz, masks


def seam_interior_ratio(velocity, indices):
    group = velocity[:, indices]
    interior = np.delete(group, SEAM, axis=0)
    return prior.rms(group[SEAM]) / prior.rms(interior)


def self_test():
    hz, masks = frequency_masks()
    assert abs(hz[1] - 15 / 49) < 1e-12
    a = np.asarray([1 + 1j, 0 + 0j])
    assert spectral_cosine(a, a) == 1.0
    assert spectral_cosine(a, 1j * a) == 0.0
    assert amplitude_ratio(2 * a, a) == 2.0
    assert len(prior.GROUPS["arm8"]) == 8
    assert len(prior.GROUPS["fingers36"]) == 36
    print("frequency masks and spectral arithmetic passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    assert len(sys.argv) == 1
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    self_test()
    reference = json.loads(SOURCE.read_text(encoding="utf-8"))
    assert reference["status"] == "ARCHIVED_FINGER_NOISE_CONTROL_ONLY"
    assert reference["script_sha256"] == prior.digest(prior.__file__)
    indexed = {(row["offset"], row["chain"], row["seed"]): row
               for row in reference["cases"]}
    assert len(indexed) == 40
    mean = np.load(prior.STATS / "axis_angle_mean.npy", allow_pickle=False)
    std = np.maximum(np.load(prior.STATS / "axis_angle_std.npy", allow_pickle=False), .01)
    assert mean.shape == std.shape == (141,)
    assert prior.digest(prior.STATS / "axis_angle_mean.npy") == (
        reference["stats_sha256"]["axis_angle_mean.npy"])
    assert prior.digest(prior.STATS / "axis_angle_std.npy") == (
        reference["stats_sha256"]["axis_angle_std.npy"])
    windows = []
    for offset in range(1, 6):
        folder = BASE / ("gesture_only_ode_fulltrace" if offset == 1 else
                         f"gesture_only_ode_fulltrace_o{offset}")
        report_file = folder / "report.json"
        states_file = folder / "selected_states.npz"
        assert prior.digest(report_file) == reference["input_sha256"][str(offset)]["report"]
        assert prior.digest(states_file) == reference["input_sha256"][str(offset)]["states"]
        report = json.loads(report_file.read_text(encoding="utf-8"))
        assert report["status"] == "EIGHT_WINDOW_EXACT_REPLAY_FULL_FREE_STATE_TRACE"
        assert all(row["model_calls"] == 200 and row["max_abs_replay_difference"] == 0
                   for row in report["replays"])
        with np.load(states_file, allow_pickle=False) as saved:
            assert saved["selected_steps"].tolist() == [0, 15, 25, 35, 39, 45, 49]
            assert np.allclose(saved["times"], [1, .7, .5, .3, .22, .1, .02], atol=1e-6)
            item = {"target": saved["target"].copy(),
                    "initial": {seed: saved[f"state__{seed}"][0].copy()
                                for seed in SEEDS},
                    "final": {seed: saved[f"final__{seed}"].copy()
                              for seed in SEEDS}}
        assert item["target"].shape == (4, 34, 192)
        assert all(item["initial"][seed].shape == (4, 34, 141) and
                   item["final"][seed].shape == (4, 34, 141) for seed in SEEDS)
        windows.append(item)
    for before, after in zip(windows[:-1], windows[1:]):
        assert np.array_equal(before["target"][:, 10:34], after["target"][:, :24])
    _, masks = frequency_masks()
    cases = []
    for chain in range(4):
        gt_raw = np.concatenate([item["target"][chain, 20:30, :141]
                                 for item in windows], axis=0)
        gt_vel = velocities(gt_raw, mean, std)
        gt_fft = np.fft.rfft(gt_vel, axis=0, norm="ortho")
        for seed in SEEDS:
            other = SEEDS[1] if seed == SEEDS[0] else SEEDS[0]
            initial_raw = np.concatenate([item["initial"][seed][chain, 20:30]
                                          for item in windows], axis=0)
            crossed_raw = np.concatenate([item["initial"][other][chain, 20:30]
                                          for item in windows], axis=0)
            final_raw = np.concatenate([item["final"][seed][chain, 20:30]
                                        for item in windows], axis=0)
            initial_vel = velocities(initial_raw, mean, std)
            crossed_vel = velocities(crossed_raw, mean, std)
            final_vel = velocities(final_raw, mean, std)
            spectra = {"own": np.fft.rfft(initial_vel, axis=0, norm="ortho"),
                       "cross": np.fft.rfft(crossed_vel, axis=0, norm="ortho"),
                       "final": np.fft.rfft(final_vel, axis=0, norm="ortho"),
                       "gt": gt_fft}
            for offset, item in enumerate(windows, 1):
                old = indexed[offset, chain + 1, seed]
                for name, indices in prior.GROUPS.items():
                    actual_final = prior.rms(prior.jerk(
                        item["final"][seed][chain], mean, std)[:, indices])
                    actual_gt = prior.rms(prior.jerk(
                        item["target"][chain, :, :141], mean, std)[:, indices])
                    assert abs(actual_final - old["groups"][name]["final_jerk_rms"]) <= 1e-6
                    assert abs(actual_gt - old["groups"][name]["gt_jerk_rms"]) <= 1e-6
            groups = {}
            for name, indices in prior.GROUPS.items():
                bands = {}
                for band, mask in masks.items():
                    own = spectra["own"][mask][:, indices]
                    crossed = spectra["cross"][mask][:, indices]
                    final = spectra["final"][mask][:, indices]
                    gt = spectra["gt"][mask][:, indices]
                    bands[band] = {
                        "own_noise_to_final_cosine": spectral_cosine(own, final),
                        "cross_seed_noise_to_final_cosine": spectral_cosine(crossed, final),
                        "own_noise_to_gt_cosine": spectral_cosine(own, gt),
                        "final_to_gt_velocity_amplitude_ratio": amplitude_ratio(final, gt),
                    }
                groups[name] = {
                    "bands": bands,
                    "final_seam_to_interior_velocity_rms": seam_interior_ratio(
                        final_vel, indices),
                    "gt_seam_to_interior_velocity_rms": seam_interior_ratio(gt_vel, indices),
                }
            cases.append({"chain": chain + 1, "seed": seed, "groups": groups})
    assert len(cases) == 8
    aggregate = {}
    for group in prior.GROUPS:
        bands = {}
        for band in masks:
            rows = [case["groups"][group]["bands"][band] for case in cases]
            own = np.asarray([row["own_noise_to_final_cosine"] for row in rows])
            cross = np.asarray([row["cross_seed_noise_to_final_cosine"] for row in rows])
            bands[band] = {
                "own_noise_to_final_cosine_mean": float(own.mean()),
                "cross_seed_noise_to_final_cosine_mean": float(cross.mean()),
                "own_minus_cross_mean": float((own - cross).mean()),
                "own_greater_than_cross_count": int(np.count_nonzero(own > cross)),
                "final_to_gt_velocity_amplitude_ratio_mean": float(np.mean([
                    row["final_to_gt_velocity_amplitude_ratio"] for row in rows])),
            }
        aggregate[group] = {
            "bands": bands,
            "final_seam_to_interior_velocity_rms_mean": float(np.mean([
                case["groups"][group]["final_seam_to_interior_velocity_rms"]
                for case in cases])),
            "gt_seam_to_interior_velocity_rms_mean": float(np.mean([
                case["groups"][group]["gt_seam_to_interior_velocity_rms"]
                for case in cases])),
        }
    arm = aggregate["arm8"]["bands"]
    high = arm["high_3_7_5_hz"]
    low = arm["low_0_1_hz"]
    criterion = (high["own_minus_cross_mean"] >= .3 and
                 high["own_greater_than_cross_count"] >= 6 and
                 low["own_minus_cross_mean"] <= .1)
    result = {
        "status": "ARCHIVED_FIVE_WINDOW_SEED_FREQUENCY_ONLY",
        "script_sha256": prior.digest(__file__),
        "e079_json_sha256": prior.digest(SOURCE),
        "frames": 50, "velocity_samples": 49, "fps": FPS,
        "frequencies_hz": np.fft.rfftfreq(49, d=1.0 / FPS).tolist(),
        "band_bin_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "case_count": len(cases),
        "aggregate": aggregate, "cases": cases,
        "arm_frequency_separation_descriptive_criterion_met": criterion,
        "limitations": [
            "Eight related chain-seed units from previously viewed design windows, not confirmation.",
            "Four commit seams occur in the 49-velocity FFT; seam/interior ratios are reported.",
            "Lowest nonzero frequency is 0.306 Hz; slower trends cannot be assessed.",
            "Spectral alignment is not causal evidence of unwanted noise leakage or trainability.",
            "No new model, sampling, checkpoint, validation confirmation or optimizer use.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "aggregate": aggregate,
                      "arm_criterion": criterion}, indent=2))


if __name__ == "__main__":
    main()
