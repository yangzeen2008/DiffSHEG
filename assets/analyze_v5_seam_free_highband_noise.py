"""E-081: high-frequency seed fingerprint within committed windows only."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import analyze_v5_finger_noise_fingerprint_extension as prior
import analyze_v5_seed_frequency_separability as spectral


ROOT = Path(__file__).resolve().parents[1]
BASE = prior.BASE
E079 = BASE / "finger_noise_fingerprint_extension.json"
E080 = BASE / "seed_frequency_separability.json"
OUT = BASE / "seam_free_highband_noise.json"
SEEDS = prior.SEEDS
FREQ = np.fft.rfftfreq(9, d=1.0 / 15.0)
HIGH = (FREQ >= 3) & (FREQ <= 7.5)


def velocity9(raw, mean, std):
    assert raw.shape == (34, 141)
    angles = (raw[20:30] * std + mean).reshape(10, 47, 3)
    rotations = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(
        10, 47, 3, 3)
    relative = np.swapaxes(rotations[:-1], -1, -2) @ rotations[1:]
    return np.rad2deg(Rotation.from_matrix(relative.reshape(-1, 3, 3))
                      .as_rotvec().reshape(9, 47, 3))


def self_test():
    assert HIGH.sum() == 3
    assert np.allclose(FREQ[HIGH], [10 / 3, 5, 20 / 3])
    example = np.arange(9.0)
    assert np.fft.rfft(example, norm="ortho").shape == (5,)
    print("seam-free high-frequency bins passed")


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        self_test()
        return
    assert len(sys.argv) == 1
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    self_test()
    older = json.loads(E079.read_text(encoding="utf-8"))
    latest = json.loads(E080.read_text(encoding="utf-8"))
    assert older["status"] == "ARCHIVED_FINGER_NOISE_CONTROL_ONLY"
    assert latest["status"] == "ARCHIVED_FIVE_WINDOW_SEED_FREQUENCY_ONLY"
    assert latest["arm_frequency_separation_descriptive_criterion_met"] is False
    assert latest["e079_json_sha256"] == prior.digest(E079)
    assert older["script_sha256"] == prior.digest(prior.__file__)
    assert latest["script_sha256"] == prior.digest(spectral.__file__)
    indexed = {(row["offset"], row["chain"], row["seed"]): row
               for row in older["cases"]}
    assert len(indexed) == 40
    mean = np.load(prior.STATS / "axis_angle_mean.npy", allow_pickle=False)
    std = np.maximum(np.load(prior.STATS / "axis_angle_std.npy", allow_pickle=False), .01)
    assert mean.shape == std.shape == (141,)
    cases = []
    for offset in range(1, 6):
        folder = BASE / ("gesture_only_ode_fulltrace" if offset == 1 else
                         f"gesture_only_ode_fulltrace_o{offset}")
        report_file = folder / "report.json"
        states_file = folder / "selected_states.npz"
        assert prior.digest(report_file) == older["input_sha256"][str(offset)]["report"]
        assert prior.digest(states_file) == older["input_sha256"][str(offset)]["states"]
        with np.load(states_file, allow_pickle=False) as saved:
            target = saved["target"].copy()
            initial = {seed: saved[f"state__{seed}"][0].copy() for seed in SEEDS}
            final = {seed: saved[f"final__{seed}"].copy() for seed in SEEDS}
        assert target.shape == (4, 34, 192)
        assert all(initial[seed].shape == (4, 34, 141) and
                   final[seed].shape == (4, 34, 141) for seed in SEEDS)
        for chain in range(4):
            gt_raw = target[chain, :, :141]
            gt_spectrum = np.fft.rfft(velocity9(gt_raw, mean, std),
                                     axis=0, norm="ortho")[HIGH]
            for seed in SEEDS:
                other = SEEDS[1] if seed == SEEDS[0] else SEEDS[0]
                own_raw = initial[seed][chain]
                crossed_raw = initial[other][chain]
                final_raw = final[seed][chain]
                own_spectrum = np.fft.rfft(velocity9(own_raw, mean, std),
                                          axis=0, norm="ortho")[HIGH]
                cross_spectrum = np.fft.rfft(velocity9(crossed_raw, mean, std),
                                            axis=0, norm="ortho")[HIGH]
                final_spectrum = np.fft.rfft(velocity9(final_raw, mean, std),
                                            axis=0, norm="ortho")[HIGH]
                old = indexed[offset, chain + 1, seed]
                groups = {}
                for name, indices in prior.GROUPS.items():
                    final_jerk = prior.rms(prior.jerk(final_raw, mean, std)[:, indices])
                    gt_jerk = prior.rms(prior.jerk(gt_raw, mean, std)[:, indices])
                    assert abs(final_jerk - old["groups"][name]["final_jerk_rms"]) <= 1e-6
                    assert abs(gt_jerk - old["groups"][name]["gt_jerk_rms"]) <= 1e-6
                    own = own_spectrum[:, indices]
                    cross = cross_spectrum[:, indices]
                    output = final_spectrum[:, indices]
                    truth = gt_spectrum[:, indices]
                    groups[name] = {
                        "own_noise_to_final_high_cosine": spectral.spectral_cosine(
                            own, output),
                        "cross_seed_noise_to_final_high_cosine": spectral.spectral_cosine(
                            cross, output),
                        "own_noise_to_gt_high_cosine": spectral.spectral_cosine(own, truth),
                        "final_to_gt_high_velocity_amplitude_ratio":
                            spectral.amplitude_ratio(output, truth),
                    }
                cases.append({"offset": offset, "chain": chain + 1,
                              "seed": seed, "groups": groups})
    assert len(cases) == 40
    aggregate = {}
    for name in prior.GROUPS:
        rows = [row["groups"][name] for row in cases]
        own = np.asarray([row["own_noise_to_final_high_cosine"] for row in rows])
        cross = np.asarray([row["cross_seed_noise_to_final_high_cosine"] for row in rows])
        ratios = np.asarray([row["final_to_gt_high_velocity_amplitude_ratio"]
                             for row in rows])
        aggregate[name] = {
            "own_noise_to_final_high_cosine_mean": float(own.mean()),
            "cross_seed_noise_to_final_high_cosine_mean": float(cross.mean()),
            "own_minus_cross_high_cosine_mean": float((own - cross).mean()),
            "own_greater_than_cross_count": int(np.count_nonzero(own > cross)),
            "final_to_gt_high_amplitude_ratio_median": float(np.median(ratios)),
            "final_to_gt_high_amplitude_ratio_mean": float(ratios.mean()),
            "final_to_gt_high_amplitude_ratio_over_1_2_count": int(
                np.count_nonzero(ratios > 1.2)),
        }
    arm = aggregate["arm8"]
    criterion = (arm["own_minus_cross_high_cosine_mean"] >= .3 and
                 arm["own_greater_than_cross_count"] >= 32 and
                 arm["final_to_gt_high_amplitude_ratio_over_1_2_count"] >= 30)
    result = {
        "status": "ARCHIVED_SEAM_FREE_HIGHBAND_ONLY",
        "script_sha256": prior.digest(__file__),
        "e079_json_sha256": prior.digest(E079),
        "e080_json_sha256": prior.digest(E080),
        "case_count": len(cases),
        "velocity_samples_per_window": 9,
        "high_frequency_bins_hz": FREQ[HIGH].tolist(),
        "aggregate": aggregate, "cases": cases,
        "arm_within_window_descriptive_criterion_met": criterion,
        "limitations": [
            "Nine velocities per 10-frame committed segment cannot resolve 0-1 Hz.",
            "Same previously viewed design windows; chain-seed-window cases are correlated.",
            "Frequency-domain seed alignment does not establish unwanted noise leakage.",
            "No seam velocity in the FFT; separate seam ratios are only in E-080.",
            "No model, sampling, checkpoint, confirmation validation or optimizer executed.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "aggregate": aggregate,
                      "arm_criterion": criterion}, indent=2))


if __name__ == "__main__":
    main()
