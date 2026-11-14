"""Safely preflight and launch root-motion smoke or five-epoch pilot runs.

This wrapper deliberately has no 500-epoch profile.  Both profiles reuse the
same canonical cache and explicit 24-known/10-future training contract.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import server_sync_training as remote

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_LAYOUT_ID


EXPERIMENT = "beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1"
SMOKE_EXPERIMENT = "beat_FM_aa_x0_aligned_sync_v2_root_smoke_v1"
CACHE_NAME = "beat_4english_15_141_sync_v2"

remote.EXPERIMENT = EXPERIMENT
remote.CACHE_NAME = CACHE_NAME
remote.LOG_RELATIVE = f"logs/train_{EXPERIMENT}.log"
remote.QUEUE_LOG_RELATIVE = f"logs/queue_{EXPERIMENT}.log"
remote.MODEL_RELATIVE = f"checkpoints/beat/{EXPERIMENT}/model"
remote.EXPECTED = {
    "train": {"samples": 38468, "motion_cache_id": None},
    "val": {"samples": 4609, "motion_cache_id": None},
}
remote.EXPECTED_GESTURE_LAYOUT = CANONICAL_SPINE_NECK_141_LAYOUT_ID
remote.CODE_FILES = (
    "runner.py",
    "options/base_options.py",
    "options/train_options.py",
    "datasets/beat.py",
    "datasets/rotation_converter.py",
    "datasets/beat_bvh_layout.py",
    "models/flow_matching.py",
    "models/transformer.py",
    "trainers/ddpm_beat_trainer.py",
    "utils/temporal_training.py",
    "utils/prefix_conditioning.py",
    "utils/cache_versions.py",
    "utils/rotation_contract.py",
    "utils/training_safety.py",
    "utils/hubert.py",
)
remote.TRAIN_ARGS = (
    "python", "-u", "runner.py",
    "--dataset_name", "beat",
    "--name", EXPERIMENT,
    "--mode", "train",
    "--flow_matching",
    "--fm_expression_condition", "x0",
    "--fm_solver", "rk4",
    "--fm_sample_steps", "50",
    "--fm_transition_blend", "0",
    "--fm_release_mode", "fixed",
    "--fm_rotation_speed_limit_deg", "0",
    "--fm_rotation_smoothing_strength", "0",
    "--fm_prefix_condition",
    "--fm_prefix_frames", "24",
    "--fm_prefix_loss_free_only",
    "--fm_prefix_unconditional_prob", "0.2",
    "--fm_prefix_context_noise_std", "0.02",
    "--fm_eval_unconditional_samples", "64",
    "--n_poses", "34",
    "--num_epochs", "5",
    "--batch_size", "256",
    "--lr", "0.0002",
    "--addHubert", "True",
    "--encode_hubert", "True",
    "--unidiffuser", "True",
    "--axis_angle", "True",
    "--add_vel_loss", "True",
    "--vel_loss_weight", "100",
    "--acc_loss_weight", "50",
    "--jerk_loss_weight", "10",
    "--x0_rec_weight", "100",
    "--temporal_arm_weight", "4",
    "--temporal_forearm_weight", "6",
    "--temporal_free_tail_frames", "10",
    "--temporal_free_tail_weight", "2",
    "--temporal_boundary_prefix_frames", "24",
    "--temporal_boundary_radius", "2",
    "--temporal_boundary_weight", "4",
    "--temporal_tail_loss_weight", "25",
    "--temporal_tail_fraction", "0.1",
    "--grad_accum_steps", "1",
    "--diversity_loss_weight", "0",
    "--eval_every_e", "1",
    "--max_eval_samples", "512",
    "--latest_every_e", "1",
    "--save_every_e", "5",
    "--no_fgd",
    "--gpu_id", "0",
    "--beat_cache_name", CACHE_NAME,
    "--seed", "1234",
    "--workers", "32",
    "--persistent_workers", "True",
    "--prefetch_factor", "2",
    "--non_blocking_transfer", "True",
)

PILOT_TRAIN_ARGS = remote.TRAIN_ARGS


def _replace_value(arguments: tuple[str, ...], flag: str, value: str) -> tuple[str, ...]:
    updated = list(arguments)
    position = updated.index(flag)
    updated[position + 1] = value
    return tuple(updated)


def _remove_pair(arguments: tuple[str, ...], flag: str) -> tuple[str, ...]:
    updated = list(arguments)
    position = updated.index(flag)
    del updated[position:position + 2]
    return tuple(updated)


SMOKE_TRAIN_ARGS = PILOT_TRAIN_ARGS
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
    SMOKE_TRAIN_ARGS = _replace_value(SMOKE_TRAIN_ARGS, _flag, _value)
SMOKE_TRAIN_ARGS = _remove_pair(SMOKE_TRAIN_ARGS, "--prefetch_factor") + ("--debug",)


def configure_profile(profile: str) -> tuple[str, tuple[str, ...]]:
    if profile == "smoke":
        experiment = SMOKE_EXPERIMENT
        train_args = SMOKE_TRAIN_ARGS
    else:
        experiment = EXPERIMENT
        train_args = PILOT_TRAIN_ARGS
    remote.EXPERIMENT = experiment
    remote.LOG_RELATIVE = f"logs/train_{experiment}.log"
    remote.QUEUE_LOG_RELATIVE = f"logs/queue_{experiment}.log"
    remote.MODEL_RELATIVE = f"checkpoints/beat/{experiment}/model"
    remote.TRAIN_ARGS = train_args
    return experiment, train_args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("command", "preflight", "start", "status", "inspect"))
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--port", type=int, default=48360)
    parser.add_argument("--wait-seconds", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment, train_args = configure_profile(args.profile)
    if args.action == "command":
        print("ROOT_MOTION_PILOT=" + json.dumps({
            "profile": args.profile,
            "experiment": experiment,
            "cache": CACHE_NAME,
            "train_args": train_args,
            "safety_layer": {
                "rotation_speed_limit_deg": 0,
                "rotation_smoothing_strength": 0,
            },
        }, indent=2, ensure_ascii=False))
        return

    try:
        client = remote.connect(args.port)
    except Exception as error:
        raise SystemExit(
            "Root-motion pilot preflight could not reach the training server; "
            "the instance is likely stopped or SSH is not ready. No training was started. "
            f"({type(error).__name__}: {error})"
        ) from None
    try:
        if args.action == "preflight":
            result = remote.preflight(client)
        elif args.action == "start":
            result = remote.start(client, args.wait_seconds)
        elif args.action == "status":
            result = {"snapshot": remote.status_snapshot(client)}
        else:
            result = {"snapshot": remote.detailed_training_snapshot(client)}
    finally:
        client.close()
    print("ROOT_MOTION_PILOT=" + json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
