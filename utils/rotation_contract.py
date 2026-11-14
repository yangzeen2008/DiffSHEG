"""Fail-closed identities for corrected rotation targets and training logic."""

import hashlib
import json
from pathlib import Path
import numpy as np

from utils.cache_versions import (
    AXIS_ANGLE_CONVENTION, AXIS_ANGLE_STATS_MANIFEST, TRAINING_LOGIC_VERSION,
)


def axis_angle_stats_identity(directory):
    directory = Path(directory)
    mean = np.load(directory / 'axis_angle_mean.npy', allow_pickle=False)
    std = np.load(directory / 'axis_angle_std.npy', allow_pickle=False)
    if (mean.ndim != 1 or mean.size == 0 or mean.size % 3 or mean.shape != std.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any()):
        raise ValueError('Rotation statistics must be finite matching 3J vectors with nonnegative std')
    return {
        "axis_angle_convention": AXIS_ANGLE_CONVENTION,
        "files": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("axis_angle_mean.npy", "axis_angle_std.npy")
        },
    }


def write_axis_angle_stats_manifest(directory):
    """Call only after successfully recomputing both complete training stats."""
    payload = axis_angle_stats_identity(directory)
    (Path(directory) / AXIS_ANGLE_STATS_MANIFEST).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def validate_axis_angle_stats(directory):
    try:
        actual = json.loads(
            (Path(directory) / AXIS_ANGLE_STATS_MANIFEST).read_text(encoding="utf-8")
        )
        expected = axis_angle_stats_identity(directory)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            "Missing/unreadable rotation statistics contract. Recompute stats "
            "and motion caches in a NEW versioned dataset; do not relabel old stats."
        ) from exc
    if actual != expected:
        raise RuntimeError("Rotation statistics convention/hash mismatch; rebuild in a new dataset.")
    return hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


def validate_training_logic_checkpoint(saved_config):
    """Old weights remain available for diagnostics, never silent resumption."""
    if (saved_config or {}).get("training_logic_version") != TRAINING_LOGIC_VERSION:
        raise RuntimeError(
            "Checkpoint predates the corrected rotation/prefix training contract. "
            "Start a fresh bounded experiment with verified matching stats/caches; "
            "resuming the old experiment is not supported."
        )


def validate_checkpoint_statistics(saved_config, current_stats_id):
    """New/legacy rotation normalizations must never mix, including inference."""
    saved_stats_id = (saved_config or {}).get('axis_angle_stats_id')
    if saved_stats_id != current_stats_id:
        raise RuntimeError(
            'Checkpoint rotation statistics mismatch (including inference). '
            'Use the exact statistics bound to this checkpoint; do not mix old '
            'weights and rebuilt normalization.'
        )
