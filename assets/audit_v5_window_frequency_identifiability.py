"""Checkpoint-bound, read-only Fourier identifiability of 20+10+4 support."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from utils.prefix_conditioning import future_derivative_mask, make_ground_truth_prefix_condition


BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
CHECKPOINT = ROOT / "checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/model/ckpt_e004.tar"
OUT = BASE / "window_frequency_identifiability_v1.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def basis_metrics(rows, n, bins=(0, 1, 2)):
    exponent = np.exp(-2j * np.pi * np.outer(rows, bins) / n)
    first, second = exponent[:, 1], exponent[:, 2]
    coherence = float(abs(np.vdot(first, second)) /
                      (np.linalg.norm(first) * np.linalg.norm(second)))
    return {"support_velocity_count": len(rows),
            "nonzero_low_bin_coherence": coherence,
            "dc_and_two_low_bins_condition_number": float(np.linalg.cond(exponent)),
            "effective_first_nonzero_hz": 15 / len(rows)}


def main():
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    bound = json.loads((BASE / "generated_history_screen/protocol.json").read_text(encoding="utf-8"))
    checkpoint_hash = sha256(CHECKPOINT)
    assert checkpoint_hash == bound["checkpoint_sha256"]
    config = torch.load(CHECKPOINT, map_location="cpu")["config"]
    assert (config["n_poses"], config["fm_prefix_frames"],
            config["fm_future_lookahead_frames"], config["fps"],
            config["pose_fps"]) == (34, 20, 4, 15, 15)
    total, known, lookahead, fps = 34, 20, 4, 15
    commit = total - known - lookahead
    template = torch.zeros((1, total, 1))
    condition = make_ground_truth_prefix_condition(template, known)
    mask = future_derivative_mask(torch.ones((1, total)), condition, order=1)[0]
    endpoints = torch.arange(1, total)
    generated_endpoints = endpoints[mask.bool()].tolist()
    assert generated_endpoints == list(range(known, total))
    commit_endpoints = [item for item in generated_endpoints if item < known + commit]
    assert commit_endpoints == list(range(20, 30))
    full_velocity_count = total - 1
    grid = np.fft.rfftfreq(full_velocity_count, d=1 / fps)
    low_bins = [(int(k), float(value)) for k, value in enumerate(grid)
                if 0 < value < 1]
    assert len(low_bins) == 2 and [key for key, _ in low_bins] == [1, 2]
    # Velocity endpoint j maps to zero-based FFT row j-1.
    free_rows = np.array(generated_endpoints) - 1
    commit_rows = np.array(commit_endpoints) - 1
    result = {
        "status": "READ_ONLY_CHECKPOINT_BOUND_FREQUENCY_IDENTIFIABILITY",
        "checkpoint_sha256": checkpoint_hash,
        "fps": fps, "poses": total, "known_frames": known,
        "commit_frames": commit, "lookahead_frames": lookahead,
        "full_velocity_count": full_velocity_count,
        "fixed_known_known_velocity_count": known - 1,
        "generated_dependent_velocity_endpoints": generated_endpoints,
        "committed_dependent_velocity_endpoints": commit_endpoints,
        "full_velocity_first_nonzero_hz": float(grid[1]),
        "full_velocity_nonzero_below_1_hz": low_bins,
        "generated_support": basis_metrics(free_rows, full_velocity_count),
        "commit_support": basis_metrics(commit_rows, full_velocity_count),
        "free_only_internal_velocity_first_nonzero_hz": fps / (total - known - 1),
        "commit_only_internal_velocity_first_nonzero_hz": fps / (commit - 1),
        "model_loaded": False, "training_updates": 0,
        "limitations": [
            "Fourier basis conditioning is a linear support calculation, not a measured physical-SO3 training gradient.",
            "Known prefix can still provide low-frequency context; poor per-window bin separation does not prohibit long-range motion.",
            "This does not identify a diversity-preserving spectral loss or authorize a new training experiment.",
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in
                      ("full_velocity_first_nonzero_hz", "full_velocity_nonzero_below_1_hz",
                       "generated_support", "commit_support")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
