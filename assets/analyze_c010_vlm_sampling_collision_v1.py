"""Synthetic SO(3) frame-selection collision; standard library analysis only."""
import hashlib
import json
import math
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(r"F:\study\DiffSHEG")
OUT = ROOT / "logs/c010_vlm_observability_CPU_20261102"
N = 60


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def amp2(q):
    return sum((q[i] - q[j]) ** 2 for i in range(N) for j in range(i)) / (N * (N - 1) // 2)


def third(q):
    return [q[i + 3] - 3 * q[i + 2] + 3 * q[i + 1] - q[i] for i in range(N - 3)]


def energy(q):
    d = third(q)
    return sum(x * x for x in d) / len(d)


def rational(x):
    return {"numerator": x.numerator, "denominator": x.denominator, "float": float(x)}


def permute(ticks, observed):
    fixed = set(observed) | {0, N - 1}
    result = list(range(N))
    anchors = sorted(fixed)
    for left, right in zip(anchors[:-1], anchors[1:]):
        block = list(range(left + 1, right))
        order = sorted(block, key=lambda i: (ticks[i], i))
        zigzag = []
        low, high = 0, len(order) - 1
        while low <= high:
            zigzag.append(order[low])
            low += 1
            if low <= high:
                zigzag.append(order[high])
                high -= 1
        for dst, src in zip(block, zigzag):
            result[dst] = src
    return result


def quaternion_metrics(q):
    # Independent representation: q_z=(cos(theta/2), 0, 0, sin(theta/2)).
    pairs = [(math.cos(float(x) / 2), math.sin(float(x) / 2)) for x in q]
    pair_energy = 0.0
    for i in range(N):
        for j in range(i):
            wi, zi = pairs[i]
            wj, zj = pairs[j]
            w, z = wi * wj + zi * zj, zi * wj - wi * zj
            angle = 2 * math.atan2(abs(z), abs(w))
            pair_energy += angle * angle
    omega = []
    for (w0, z0), (w1, z1) in zip(pairs[:-1], pairs[1:]):
        w, z = w1 * w0 + z1 * z0, z1 * w0 - w1 * z0
        omega.append(2 * math.atan2(z, w))
    jerk = [omega[i + 2] - 2 * omega[i + 1] + omega[i] for i in range(len(omega) - 2)]
    return pair_energy / (N * (N - 1) // 2), sum(x * x for x in jerk) / len(jerk)


def main():
    start = time.perf_counter()
    target = OUT / "result_v1.json"
    if target.exists():
        raise RuntimeError("Preserve existing result")
    plan_path = OUT / "frozen_plan_and_sources_v1.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["N"] == N and plan["fps"] == 15
    ticks = [round(200000 * math.sin(2 * math.pi * i / N)) for i in range(N)]
    base = [Fraction(x, 1000000) for x in ticks]
    masks = {
        "uniform_1fps_plus_endpoint": sorted(set(range(0, N, 15)) | {N - 1}),
        "uniform_8_including_endpoints": [i * (N - 1) // 7 for i in range(8)],
        "last_8": list(range(N - 8, N)),
        "all_60": list(range(N)),
    }
    assert list(masks) == plan["sampling_masks"]
    baseline_amp = amp2(base)
    baseline_jerk = energy(base)
    assert baseline_jerk > 0
    cases = []
    max_q_amp_error = max_q_jerk_error = 0.0
    for name, observed in masks.items():
        order = permute(ticks, observed)
        variant = [base[i] for i in order]
        assert sorted(order) == list(range(N))
        assert sorted(variant) == sorted(base)
        assert variant[0] == base[0] and variant[-1] == base[-1]
        assert all(variant[i] == base[i] for i in observed)
        assert amp2(variant) == baseline_amp
        qe, qj = quaternion_metrics(variant)
        ve = energy(variant)
        max_q_amp_error = max(max_q_amp_error, abs(qe - float(baseline_amp)))
        max_q_jerk_error = max(max_q_jerk_error, abs(qj - float(ve)))
        assert abs(qe - float(baseline_amp)) < 1e-12
        assert abs(qj - float(ve)) < 1e-12
        if name == "all_60":
            assert variant == base and ve == baseline_jerk
        else:
            assert ve > baseline_jerk
        cases.append({
            "name": name, "observed_indices": observed,
            "observed_frame_count": len(observed),
            "changed_frame_count": sum(a != b for a, b in zip(base, variant)),
            "max_observed_angle_difference_rad": 0,
            "full_pairwise_amplitude_squared_rad2": rational(amp2(variant)),
            "third_difference_energy_rad2_per_frame6": rational(ve),
            "jerk_rms_ratio": math.sqrt(float(ve / baseline_jerk)),
            "permutation": order,
            "variant_angle_ticks": [ticks[i] for i in order],
        })
    qa, qj = quaternion_metrics(base)
    assert abs(qa - float(baseline_amp)) < 1e-12 and abs(qj - float(baseline_jerk)) < 1e-12
    result = {
        "status": "SYNTHETIC_FRAME_OBSERVATION_COLLISION_CONFIRMED",
        "scope": "Necessary information sufficiency only; no learned judge call or quality verdict",
        "N": N, "fps": 15, "angle_tick_denominator": 1000000,
        "base_angle_ticks": ticks,
        "baseline": {"full_pairwise_amplitude_squared_rad2": rational(baseline_amp), "third_difference_energy_rad2_per_frame6": rational(baseline_jerk)},
        "cases": cases,
        "independent_quaternion_max_amplitude_energy_abs_error": max_q_amp_error,
        "independent_quaternion_max_jerk_energy_abs_error": max_q_jerk_error,
        "identity_control_pass": True,
        "identical_input_implication": "For each mask, unchanged text/audio/selected frame images/timestamps imply the same judge input and conditional output distribution. A randomized judge may return different draws, but has no information enabling reliable separation of this pair.",
        "frozen_plan_sha256": sha(plan_path),
        "script_sha256": sha(Path(__file__)),
        "elapsed_seconds": time.perf_counter() - start,
        "actual": plan["actual_scope"],
        "quality_admitted": False,
    }
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert json.loads(target.read_text(encoding="utf-8")) == result
    print(json.dumps({"status": result["status"], "cases": [{"mask": x["name"], "observed": x["observed_frame_count"], "changed": x["changed_frame_count"], "jerk_rms_ratio": x["jerk_rms_ratio"]} for x in cases], "amplitude_exactly_preserved": True, "elapsed_seconds": result["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
