"""Read-only Fourier-basis identifiability for four-window gradient masks."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/multiwindow_gradient_support_v1.json"
ENDPOINTS = 40
FPS = 15


def support_metrics(indices):
    positions = np.asarray(indices, dtype=np.float64)
    modes = np.asarray((0, 1, 2), dtype=np.float64)
    basis = np.exp(-2j * np.pi * positions[:, None] * modes[None, :] / ENDPOINTS)
    first, second = basis[:, 1], basis[:, 2]
    correlation = abs(np.vdot(first, second)) / (np.linalg.norm(first) * np.linalg.norm(second))
    return {
        "differentiable_endpoint_count": len(positions),
        "first_second_low_bin_correlation": float(correlation),
        "dc_plus_two_bins_condition_number": float(np.linalg.cond(basis)),
    }


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    result = {
        "status": "READ_ONLY_FOUR_WINDOW_GRADIENT_SUPPORT_MATH",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fps": FPS,
        "generated_dependent_velocity_endpoints": ENDPOINTS,
        "low_bins_hz": [FPS * mode / ENDPOINTS for mode in (1, 2)],
        "all_four_commits_differentiable": support_metrics(range(ENDPOINTS)),
        "only_last_commit_differentiable": support_metrics(range(ENDPOINTS - 10, ENDPOINTS)),
        "validation_rows_read": 0,
        "model_forward_calls": 0,
        "training_updates": 0,
        "limitations": [
            "A Fourier-basis support calculation is not an SO(3) loss-gradient or quality test.",
            "Detaching between windows need not restrict the objective to the last ten endpoints if all four local output graphs are retained or replayed.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
