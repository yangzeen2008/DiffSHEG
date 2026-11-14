"""Validate the canonical root-motion pilot without legacy sync-v1 defaults."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import pathlib
import shlex

import numpy as np

import server_full_validation as base
import server_root_motion_pilot as root_train
import server_sync_training as cache_audit
from download_long_validation_results import CURRENT_SSH_PORT


EXPERIMENT = root_train.EXPERIMENT
CACHE_NAME = root_train.CACHE_NAME
TRAIN_WRAPPER = root_train
PREFIX_FRAMES = 24
COMMIT_FRAMES = 10
LOOKAHEAD_FRAMES = 0
CHECKPOINT = "ckpt_e004.tar"
CHECKPOINT_LABEL = "ckpt_e4"
CHECKPOINT_VARIANTS = {
    "ckpt_e004.tar": ("ckpt_e4", 4),
    "ckpt_e009.tar": ("ckpt_e9", 9),
    "ckpt_e014.tar": ("ckpt_e14", 14),
    "ckpt_e019.tar": ("ckpt_e19", 19),
    "mse_best.tar": ("BestMSE_e19", 19),
    "pck_best.tar": ("BestPCK_e16", 16),
}
HOST = "connect.westd.seetacloud.com"
PREFLIGHT_RANGES = base.PREFLIGHT_RANGES
CODE_FILES = (
    "runner.py",
    "options/base_options.py",
    "options/train_options.py",
    "datasets/beat.py",
    "datasets/beat_bvh_layout.py",
    "models/flow_matching.py",
    "models/transformer.py",
    "trainers/ddpm_beat_trainer.py",
    "utils/cache_versions.py",
    "utils/motion_metrics.py",
    "utils/prefix_conditioning.py",
    "utils/rotation_repair.py",
    "utils/temporal_training.py",
    "utils/test_selection.py",
    "utils/window_stitching.py",
)
LOCAL_METADATA_ROOT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "bvh_output" / "root_motion_validation" / "sync_v2_metadata"
)


def configure_base(protocol: str, checkpoint: str = CHECKPOINT) -> None:
    checkpoint_label, _ = CHECKPOINT_VARIANTS[checkpoint]
    sequential_protocol = protocol in ("sequential", "teacher_forced")
    base.EXPERIMENT = EXPERIMENT
    base.CHECKPOINT = checkpoint
    base.CACHE_NAME = CACHE_NAME
    base.CODE_FILES = CODE_FILES

    def result_relative(tag: str, *, output_gt: bool) -> str:
        split = "test_on_val_GT" if output_gt else "test_on_val"
        overlap = PREFIX_FRAMES if sequential_protocol else 0
        suffix = (
            f"{checkpoint_label}_sequential_overlap{PREFIX_FRAMES}_{tag}"
            if sequential_protocol
            else f"{checkpoint_label}_{tag}"
        )
        return (
            f"results/beat_34/{split}/{EXPERIMENT}/fixStart{overlap}/{suffix}"
        )

    def log_relative(tag: str) -> str:
        return f"logs/infer_root_{protocol}_{tag}.log"

    def build_args(*, blend: int, tag: str, ranges: str | None, output_gt: bool):
        del blend
        arguments = [
            "python", "runner.py",
            "--dataset_name", "beat",
            "--name", EXPERIMENT,
            "--mode", "test",
            "--test_on_val",
            "--flow_matching",
            "--fm_expression_condition", "x0",
            "--fm_solver", "rk4",
            "--fm_sample_steps", "50",
            "--fm_transition_blend", "0",
            "--fm_release_mode", "fixed",
            "--fm_prefix_condition",
            "--fm_prefix_frames", str(PREFIX_FRAMES),
            "--fm_prefix_loss_free_only",
            "--fm_prefix_unconditional_prob", "0.2",
            "--fm_prefix_context_noise_std", "0.02",
            "--fm_eval_unconditional_samples", "64",
            "--fm_rotation_speed_limit_deg", "0",
            "--fm_rotation_smoothing_strength", "0",
            "--n_poses", "34",
            "--batch_size", "60",
            "--addHubert", "True",
            "--encode_hubert", "True",
            "--unidiffuser", "True",
            "--axis_angle", "True",
            "--gpu_id", "0",
            "--beat_cache_name", CACHE_NAME,
            "--ckpt", checkpoint,
            "--overlap_len", str(PREFIX_FRAMES) if sequential_protocol else "0",
            "--test_result_tag", tag,
            "--no_fgd",
            "--workers", "8",
        ]
        if LOOKAHEAD_FRAMES:
            arguments.extend((
                "--fm_future_lookahead_frames", str(LOOKAHEAD_FRAMES)
            ))
        if sequential_protocol:
            arguments.append("--sequential_test_windows")
        if protocol == "teacher_forced":
            arguments.extend(("--sequential_prefix_source", "ground_truth"))
        if ranges:
            arguments.extend(("--test_window_ranges", ranges))
        if output_gt:
            arguments.append("--output_gt")
        return arguments

    base.result_relative = result_relative
    base.log_relative = log_relative
    base.build_args = build_args


def connect(port: int):
    """Connect with an ephemeral password that is never written to disk."""
    password = getpass.getpass("Password: ")
    base.load_connection_config = lambda _: {
        "HOST": HOST,
        "USER": "root",
        "PASS": password,
    }
    return base.connect(port)


def audit(client, checkpoint: str = CHECKPOINT) -> None:
    TRAIN_WRAPPER.configure_profile("pilot")
    cache_report = cache_audit.validate_caches(client)
    failures = [
        f"{split}: {failure}"
        for split, item in cache_report.items()
        for failure in item["failures"]
    ]
    if failures:
        raise RuntimeError("Canonical cache audit failed: " + "; ".join(failures))
    print("CANONICAL_CACHE_AUDIT=" + json.dumps(cache_report, ensure_ascii=False))
    checkpoint_path = (
        f"checkpoints/beat/{EXPERIMENT}/model/{checkpoint}"
    )
    fields = (
        "beat_cache_name", "n_poses", "flow_matching", "unidiffuser",
        "axis_angle", "fm_expression_condition", "fm_transition_blend",
        "fm_prefix_condition", "fm_prefix_frames", "fm_prefix_loss_free_only",
        "fm_future_lookahead_frames",
        "fm_prefix_unconditional_prob", "fm_prefix_context_noise_std",
        "fm_rotation_speed_limit_deg", "fm_rotation_smoothing_strength",
        "motion_cache_ids", "hubert_cache_bindings",
    )
    script = (
        "import json,torch;"
        f"c=torch.load({checkpoint_path!r},map_location='cpu');"
        f"f={fields!r};"
        "cfg=c.get('config',{});"
        "print('ROOT_CHECKPOINT_CONFIG='+json.dumps({"
        "'epoch':c.get('ep'),'config':{k:cfg.get(k) for k in f}},sort_keys=True))"
    )
    checkpoint_output = cache_audit.run(
        client,
        cache_audit.environment("python -c " + shlex.quote(script)),
        timeout=180,
    )
    payload_line = next(
        (
            line for line in checkpoint_output.splitlines()
            if line.startswith("ROOT_CHECKPOINT_CONFIG=")
        ),
        None,
    )
    if payload_line is None:
        raise RuntimeError("Checkpoint config audit returned no parseable payload")
    checkpoint_payload = json.loads(payload_line.split("=", 1)[1])
    config = checkpoint_payload["config"]
    expected = {
        "beat_cache_name": CACHE_NAME,
        "n_poses": 34,
        "flow_matching": True,
        "unidiffuser": True,
        "axis_angle": True,
        "fm_expression_condition": "x0",
        "fm_transition_blend": 0,
        "fm_prefix_condition": True,
        "fm_prefix_frames": PREFIX_FRAMES,
        "fm_future_lookahead_frames": LOOKAHEAD_FRAMES,
        "fm_prefix_loss_free_only": True,
        "fm_prefix_unconditional_prob": 0.2,
        "fm_prefix_context_noise_std": 0.02,
        "fm_rotation_speed_limit_deg": 0.0,
        "fm_rotation_smoothing_strength": 0.0,
    }
    config_failures = [
        f"{key}: checkpoint={config.get(key)!r}, expected={value!r}"
        for key, value in expected.items()
        if config.get(key) != value
    ]
    expected_epoch = CHECKPOINT_VARIANTS[checkpoint][1]
    if checkpoint_payload.get("epoch") != expected_epoch:
        config_failures.append(
            f"epoch: checkpoint={checkpoint_payload.get('epoch')!r}, "
            f"expected={expected_epoch}"
        )
    for split, item in cache_report.items():
        cache_id = item["motion_cache_id"]
        if (config.get("motion_cache_ids") or {}).get(split) != cache_id:
            config_failures.append(f"{split} motion cache binding mismatch")
        hubert = (config.get("hubert_cache_bindings") or {}).get(split) or {}
        if hubert.get("source_motion_cache_id") != cache_id:
            config_failures.append(f"{split} HuBERT cache binding mismatch")
    if config_failures:
        raise RuntimeError(
            "Checkpoint configuration audit failed: " + "; ".join(config_failures)
        )
    print(payload_line)
    base.audit(client)


def download_metadata(client) -> None:
    """Download the exact cache statistics/manifests used by the pilot."""
    cache_root = f"data/BEAT/beat_cache/{CACHE_NAME}"
    relatives = (
        "train/bvh_rot/bvh_mean.npy",
        "train/bvh_rot/bvh_std.npy",
        "train/axis_angle_mean.npy",
        "train/axis_angle_std.npy",
        "train/temporal_alignment_manifest.json",
        "train/bvh_rot_cache_len34_stride10/motion_manifest.json",
        "val/temporal_alignment_manifest.json",
        "val/bvh_rot_cache_len34_stride10/motion_manifest.json",
    )
    downloaded = {}
    sftp = client.open_sftp()
    try:
        for relative in relatives:
            destination = LOCAL_METADATA_ROOT / pathlib.PurePosixPath(relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(destination.suffix + ".part")
            sftp.get(
                f"{base.REMOTE_ROOT}/{cache_root}/{relative}",
                str(partial),
            )
            os.replace(partial, destination)
            digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            downloaded[relative] = {
                "bytes": destination.stat().st_size,
                "sha256": digest,
            }
            if destination.suffix == ".npy":
                values = np.load(destination)
                downloaded[relative]["shape"] = list(values.shape)
                downloaded[relative]["finite"] = bool(np.isfinite(values).all())
    finally:
        sftp.close()
    print("ROOT_METADATA_DOWNLOAD=" + json.dumps(downloaded, sort_keys=True))


def audit_checkpoint_variants(client) -> None:
    """Inspect metadata and numerical integrity for every retained probe variant."""
    model_root = f"checkpoints/beat/{EXPERIMENT}/model"
    script = r'''
import gc
import json
import torch
names = (
    "ckpt_e004.tar", "ckpt_e009.tar", "ckpt_e014.tar", "ckpt_e019.tar",
    "latest.tar", "mse_best.tar", "pck_best.tar",
)
for name in names:
    checkpoint = torch.load(f"CHECKPOINT_ROOT/{name}", map_location="cpu")
    tensor_count = 0
    tensor_values = 0
    nonfinite = []
    stack = [("checkpoint", checkpoint)]
    while stack:
        path, value = stack.pop()
        if torch.is_tensor(value):
            tensor_count += 1
            tensor_values += value.numel()
            if not torch.isfinite(value).all():
                nonfinite.append(path)
        elif isinstance(value, dict):
            stack.extend((f"{path}.{key}", child) for key, child in value.items())
        elif isinstance(value, (list, tuple)):
            stack.extend((f"{path}[{index}]", child) for index, child in enumerate(value))
    print("ROOT_VARIANT=" + json.dumps({
        "name": name,
        "epoch": checkpoint.get("ep"),
        "total_it": checkpoint.get("total_it"),
        "best_fgd": checkpoint.get("best_fgd"),
        "best_mse": checkpoint.get("best_mse"),
        "best_pck": checkpoint.get("best_pck"),
        "tensor_count": tensor_count,
        "tensor_values": tensor_values,
        "nonfinite": nonfinite[:20],
    }, sort_keys=True))
    del checkpoint
    gc.collect()
'''.replace("CHECKPOINT_ROOT", model_root)
    print(cache_audit.run(
        client,
        cache_audit.environment("python - <<'PY'\n" + script + "PY"),
        timeout=600,
    ).strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=(
            "command", "audit", "start", "poll", "download_archive",
            "download_metadata", "checkpoint_variants",
        )
    )
    parser.add_argument(
        "--protocol",
        choices=("sequential", "teacher_forced", "unconditional"),
        default="sequential",
    )
    parser.add_argument(
        "--checkpoint", choices=tuple(CHECKPOINT_VARIANTS), default=CHECKPOINT
    )
    parser.add_argument("--port", type=int, default=CURRENT_SSH_PORT)
    parser.add_argument("--tag")
    parser.add_argument("--scope", choices=("preflight", "full"), default="preflight")
    parser.add_argument("--output-gt", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_base(args.protocol, args.checkpoint)
    ranges = PREFLIGHT_RANGES if args.scope == "preflight" else None
    tag = args.tag or f"{args.scope}_{args.protocol}_v1"
    if args.action == "command":
        print("ROOT_MOTION_VALIDATION=" + json.dumps({
            "experiment": EXPERIMENT,
            "cache": CACHE_NAME,
            "checkpoint": CHECKPOINT,
            "protocol": args.protocol,
            "ranges": ranges,
            "result": base.result_relative(tag, output_gt=args.output_gt),
            "arguments": base.build_args(
                blend=0, tag=tag, ranges=ranges, output_gt=args.output_gt
            ),
        }, indent=2, ensure_ascii=False))
        return

    client = connect(args.port)
    try:
        if args.action == "audit":
            audit(client, args.checkpoint)
        elif args.action == "checkpoint_variants":
            audit_checkpoint_variants(client)
        elif args.action == "download_metadata":
            audit(client, args.checkpoint)
            download_metadata(client)
        elif args.action == "start":
            audit(client, args.checkpoint)
            base.start(
                client,
                blend=0,
                tag=tag,
                ranges=ranges,
                output_gt=args.output_gt,
            )
        elif args.action == "poll":
            base.poll(client, tag=tag, output_gt=args.output_gt)
        else:
            base.download_archive(client, tag=tag, output_gt=args.output_gt)
    finally:
        client.close()


if __name__ == "__main__":
    main()
