"""Launch the bounded four-frame lookahead root-motion ablation.

This wrapper intentionally exposes only one-batch smoke and five-epoch pilot
profiles.  It reuses the audited 34-frame sync-v2 cache: 20 frames are known,
10 are committed, and the final 4 generated frames provide right context but
are discarded by long-form stitching.
"""

from __future__ import annotations

import server_root_motion_pilot as base


EXPERIMENT = "beat_FM_aa_x0_aligned_sync_v2_lookahead4_pilot_v1"
SMOKE_EXPERIMENT = "beat_FM_aa_x0_aligned_sync_v2_lookahead4_smoke_v1"


def _replace(arguments: tuple[str, ...], flag: str, value: str) -> tuple[str, ...]:
    updated = list(arguments)
    position = updated.index(flag)
    updated[position + 1] = value
    return tuple(updated)


def _insert_pair(
    arguments: tuple[str, ...], after_flag: str, flag: str, value: str
) -> tuple[str, ...]:
    updated = list(arguments)
    position = updated.index(after_flag) + 2
    updated[position:position] = [flag, value]
    return tuple(updated)


pilot_args = base.PILOT_TRAIN_ARGS
for _flag, _value in (
    ("--name", EXPERIMENT),
    ("--fm_prefix_frames", "20"),
    ("--temporal_free_tail_frames", "14"),
    ("--temporal_boundary_prefix_frames", "20"),
):
    pilot_args = _replace(pilot_args, _flag, _value)
pilot_args = _insert_pair(
    pilot_args,
    "--fm_prefix_frames",
    "--fm_future_lookahead_frames",
    "4",
)

smoke_args = pilot_args
for _flag, _value in (
    ("--name", SMOKE_EXPERIMENT),
    ("--num_epochs", "1"),
    ("--batch_size", "4"),
    ("--max_eval_samples", "4"),
    ("--latest_every_e", "1"),
    ("--save_every_e", "1"),
    ("--workers", "0"),
    ("--persistent_workers", "False"),
):
    smoke_args = _replace(smoke_args, _flag, _value)
smoke_args = base._remove_pair(smoke_args, "--prefetch_factor") + ("--debug",)

# Reuse the hardened connection, cache audit, and no-500-epoch CLI from the
# existing pilot wrapper while replacing only this ablation's immutable facts.
base.EXPERIMENT = EXPERIMENT
base.SMOKE_EXPERIMENT = SMOKE_EXPERIMENT
base.PILOT_TRAIN_ARGS = pilot_args
base.SMOKE_TRAIN_ARGS = smoke_args
base.remote.CODE_FILES = tuple(dict.fromkeys(
    base.remote.CODE_FILES + ("utils/window_stitching.py",)
))


if __name__ == "__main__":
    base.main()
