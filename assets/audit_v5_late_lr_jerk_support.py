"""Read-only E-095 physical arm-jerk partition by committed-window seam."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from analyze_v5_physical_motion_spectrum import GROUPS, axis_angle_rotations, velocity


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
SOURCE = BASE / "late_lr_pair_v1"
OUT = BASE / "late_lr_jerk_support_v1"
LABELS = ("gt", "e9", "control", "low_lr")
STARTS = (0, 1000, 2000, 3000, 4000)
ARM = GROUPS["arm8"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))


def square_mean(values: np.ndarray) -> float:
    return float(np.mean(np.square(values), dtype=np.float64))


def jerk(windows: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    assert windows.shape == (5, 20, 34, 192)
    committed = windows[:, :, 20:30, :141].reshape(5, 200, 141)
    rotations = axis_angle_rotations(committed, mean, std)
    return np.stack([np.diff(velocity(rotations[i])[:, ARM], n=2, axis=0)
                     for i in range(5)])


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Preserve existing audit: {OUT}")
    files = [SOURCE / "evaluation_data.npz", SOURCE / "summary.json", SOURCE / "report.json",
             *[SOURCE / f"{label}_rolling.npy" for label in LABELS[1:]]]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError("E-095 archived evaluation is incomplete")
    report = json.loads((SOURCE / "report.json").read_text(encoding="utf-8"))
    summary = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    assert digest(SOURCE / "evaluation_data.npz") == report["evaluation_data_sha256"]
    for label in LABELS[1:]:
        assert digest(SOURCE / f"{label}_rolling.npy") == report["evaluation"][label]["outputs"]["rolling"]
        assert [row["start"] for row in summary["models"][label]["rolling"]["chains"]] == list(STARTS)

    mask = np.zeros(197, dtype=bool)
    for edge in range(9, 190, 10):
        mask[edge - 2:edge + 1] = True
    assert (int(mask.sum()), int((~mask).sum())) == (57, 140)
    protocol = {
        "type": "read-only post-hoc support decomposition, not a quality gate",
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): digest(path) for path in files},
        "models": list(LABELS),
        "chain_starts": list(STARTS),
        "representation": "E-095 192D normalized principal axis-angle/face; first 141 channels decoded to SO(3) with archived aa_mean/aa_std",
        "support": "Five known development chains x20 rolling windows x10 committed frames; 200 unique frames/chain, 15 FPS, no postprocessing",
        "jerk": "Second difference of shortest relative SO(3) angular-velocity vectors in degrees/frame; 197 third-order stencils per 200-frame chain",
        "seam_definition": "For each of 19 committed 10-frame boundaries, all three jerk stencils containing the seam edge: indices edge-2, edge-1, edge. 57 seam and 140 interior stencils per chain; first-window cold start excluded.",
        "energy_definition": "Equal support/joints/components: mean square jerk. Excess energy is model minus GT at matching support; decomposition shares weight by stencil count. It is not causal attribution or visual naturalness.",
        "limits": "Five repeatedly used overlapping-window development clips, one sampling stream; do not treat stencils/windows as independent samples or promote a model.",
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    with np.load(SOURCE / "evaluation_data.npz", allow_pickle=False) as bank:
        arrays = {"gt": bank["target"]}
        mean, std = bank["aa_mean"], bank["aa_std"]
    assert mean.shape == std.shape == (141,) and np.all(std >= .01)
    for label in LABELS[1:]:
        arrays[label] = np.load(SOURCE / f"{label}_rolling.npy", allow_pickle=False)
        assert np.isfinite(arrays[label]).all()
        assert np.array_equal(arrays[label][:, 1:, :20], arrays[label][:, :-1, 10:30])
    data = {label: jerk(values, mean, std) for label, values in arrays.items()}
    assert all(values.shape == (5, 197, 8, 3) for values in data.values())

    def scores(values: np.ndarray) -> dict[str, float]:
        return {"interior_rms": rms(values[:, ~mask]),
                "seam_rms": rms(values[:, mask]),
                "stitched_rms": rms(values)}

    global_scores = {label: scores(values) for label, values in data.items()}
    chains = [{"start": start,
               "models": {label: {"interior_rms": rms(values[i, ~mask]),
                                   "seam_rms": rms(values[i, mask]),
                                   "stitched_rms": rms(values[i])}
                          for label, values in data.items()}}
              for i, start in enumerate(STARTS)]

    # The two disjoint masks must reconstruct the full 197-stencil energy.
    for label, score in global_scores.items():
        reconstructed = (140 * score["interior_rms"] ** 2 + 57 * score["seam_rms"] ** 2) / 197
        assert math.isclose(reconstructed, score["stitched_rms"] ** 2, abs_tol=1e-10)
        if label != "gt":
            archived = summary["models"][label]["rolling"]["global"]
            checks = ((score["interior_rms"] / global_scores["gt"]["interior_rms"],
                       archived["arm_jerk_ratio"]),
                      (score["seam_rms"] / global_scores["gt"]["seam_rms"],
                       archived["boundary_arm_jerk_ratio"]),
                      (score["stitched_rms"] / global_scores["gt"]["stitched_rms"],
                       archived["stitched_arm_jerk_ratio"]))
            if not all(math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
                       for actual, expected in checks):
                raise AssertionError(f"E-095 jerk reproduction failed for {label}: {checks}")

    def share(a: str, b: str) -> dict[str, float]:
        interior = 140 * (global_scores[a]["interior_rms"] ** 2 -
                          global_scores[b]["interior_rms"] ** 2)
        seam = 57 * (global_scores[a]["seam_rms"] ** 2 -
                     global_scores[b]["seam_rms"] ** 2)
        total = interior + seam
        if total <= 0:
            raise ValueError(f"Expected positive excess energy for {a} over {b}")
        return {"interior_energy_difference": interior,
                "seam_energy_difference": seam,
                "seam_fraction_of_difference": seam / total}

    comparisons = {
        "excess_vs_gt": {label: share(label, "gt") for label in LABELS[1:]},
        "reduction_control_to_low_lr": share("control", "low_lr"),
        "reduction_e9_to_low_lr": share("e9", "low_lr"),
        "low_lr_lower_than_control_chain_counts": {
            support: sum(row["models"]["low_lr"][support] < row["models"]["control"][support]
                         for row in chains) for support in ("interior_rms", "seam_rms")},
        "low_lr_lower_than_e9_chain_counts": {
            support: sum(row["models"]["low_lr"][support] < row["models"]["e9"][support]
                         for row in chains) for support in ("interior_rms", "seam_rms")},
    }
    result = {"protocol": "protocol.json", "sample_counts_per_chain": {"interior": 140, "seam": 57},
              "global": global_scores, "chains": chains, "comparisons": comparisons}
    (OUT / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps({"output": str(OUT / "summary.json"), "global": global_scores,
                      "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
