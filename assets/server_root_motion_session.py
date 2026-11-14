"""Ephemeral-password entry point for canonical root-motion server checks.

The password is requested through the terminal and is never written to disk.
Only bounded, predefined actions are exposed here.
"""

from __future__ import annotations

import argparse
import datetime
import getpass
import hashlib
import json
import pathlib
import shlex

import server_root_motion_pilot as pilot
import server_sync_training as remote


HOST = "connect.westd.seetacloud.com"
LOCAL_ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_ROOT_RELATIVE = "data/BEAT/beat_cache/beat_4english_15_141_sync_v2"
CACHE_BUILD_LOG_RELATIVE = "logs/build_beat_4english_15_141_sync_v2.log"
CACHE_BUILD_PID_RELATIVE = "logs/build_beat_4english_15_141_sync_v2.pid"
SYNC_FILES = (
    "runner.py",
    "preprocess_beat.py",
    "build_hubert_cache.py",
    "options/base_options.py",
    "options/train_options.py",
    "datasets/beat.py",
    "datasets/rotation_converter.py",
    "datasets/beat_bvh_layout.py",
    "models/flow_matching.py",
    "models/transformer.py",
    "trainers/ddpm_beat_trainer.py",
    "utils/cache_versions.py",
    "utils/rotation_contract.py",
    "utils/training_safety.py",
    "utils/gradient_diagnostics.py",
    "utils/hubert.py",
    "utils/motion_metrics.py",
    "utils/prefix_conditioning.py",
    "utils/rotation_repair.py",
    "utils/temporal_training.py",
    "utils/test_selection.py",
    "utils/window_stitching.py",
)


def connect(port: int):
    password = getpass.getpass("Password: ")
    remote.load_connection_config = lambda _: {
        "HOST": HOST,
        "USER": "root",
        "PASS": password,
    }
    return remote.connect(port)


def inspect_server(client) -> str:
    command = (
        "echo SERVER; date -Is; hostname; "
        "echo PROCESSES; (pgrep -af '[p]ython.*runner.py' || true); "
        "echo GPU; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total "
        "--format=csv,noheader; "
        "echo DISK; df -h /root /root/autodl-tmp 2>/dev/null; "
        "echo ROOTS; ls -ld /root/DiffSHEG /root/autodl-tmp/DiffSHEG 2>&1 || true; "
        "echo CANDIDATES; find /root /root/autodl-tmp -maxdepth 3 -type d "
        "-name DiffSHEG 2>/dev/null | sort -u; "
        "echo CACHES; find /root /root/autodl-tmp -maxdepth 7 -type d "
        "-name 'beat_4english_15_141_sync_v*' 2>/dev/null | sort -u"
    )
    return remote.run(client, remote.environment(command), timeout=180)


def inspect_data(client) -> str:
    command = (
        "echo GIT; git status --short; "
        "echo DATA_DIRS; find data/BEAT -maxdepth 5 -type d 2>/dev/null | sort; "
        "echo RAW_BVH_COUNT; find data/BEAT/raw -type f -name '*.bvh' 2>/dev/null | wc -l; "
        "echo RAW_MODALITIES; for suffix in bvh wav json TextGrid txt; do "
        "printf '%s=' \"$suffix\"; find data/BEAT/raw -type f -name \"*.$suffix\" "
        "2>/dev/null | wc -l; done; "
        "echo CACHE_SIZES; du -sh data/BEAT/raw "
        "data/BEAT/beat_cache/beat_4english_15_141_sync_v1 2>/dev/null || true; "
        "echo V1_MANIFESTS; find data/BEAT/beat_cache/beat_4english_15_141_sync_v1 "
        "-maxdepth 5 -type f \( -name '*manifest.json' -o -name 'manifest.json' \) "
        "2>/dev/null | sort"
    )
    return remote.run(client, remote.environment(command), timeout=300)


def inspect_links(client) -> str:
    command = (
        "echo LINKS; ls -la data/BEAT data/BEAT/beat_cache; "
        "echo RESOLVED; for path in data/BEAT/raw "
        "data/BEAT/beat_cache/beat_4english_15_141_sync_v1; do "
        "printf '%s -> ' \"$path\"; readlink -f \"$path\" || true; done; "
        "echo FOLLOWED_COUNTS; printf 'raw_bvh='; "
        "find -L data/BEAT/raw -type f -name '*.bvh' 2>/dev/null | wc -l; "
        "printf 'v1_train_bvh='; find -L "
        "data/BEAT/beat_cache/beat_4english_15_141_sync_v1/train/bvh_rot "
        "-type f -name '*.bvh' 2>/dev/null | wc -l; "
        "echo FOLLOWED_SIZES; du -shL data/BEAT/raw "
        "data/BEAT/beat_cache/beat_4english_15_141_sync_v1 2>/dev/null || true; "
        "echo PERSISTENT_TOP; find /root/autodl-tmp -maxdepth 4 "
        "\( -type d -o -type l \) 2>/dev/null | sort | head -n 300"
    )
    return remote.run(client, remote.environment(command), timeout=300)


def inspect_inventory(client) -> str:
    command = (
        "echo TOP_USAGE; du -h -d 2 /root/autodl-tmp 2>/dev/null | sort -h | tail -n 80; "
        "echo ARCHIVES; find /root/autodl-tmp -type f "
        "\( -iname '*.zip' -o -iname '*.tar' -o -iname '*.tar.gz' "
        "-o -iname '*.tgz' -o -iname '*.7z' \) 2>/dev/null | sort | head -n 300; "
        "echo BVH_LOCATIONS; find /root/autodl-tmp -type f -name '*.bvh' "
        "2>/dev/null | head -n 80; "
        "echo LEGACY_COUNTS; for split in train val test; do printf '%s=' \"$split\"; "
        "find data/BEAT/beat_cache/beat_4english_15_141/\"$split\"/bvh_rot "
        "-type f -name '*.bvh' 2>/dev/null | wc -l; done; "
        "echo LEGACY_WIDTH; first=$(find data/BEAT/beat_cache/beat_4english_15_141 "
        "-type f -path '*/bvh_rot/*.bvh' 2>/dev/null | head -n 1); "
        "echo FIRST=$first; if test -n \"$first\"; then "
        "awk 'NF {print \"FIELDS=\" NF; exit}' \"$first\"; fi"
    )
    return remote.run(client, remote.environment(command), timeout=600)


def audit_reclaimable_space(client) -> str:
    """Report bounded cleanup candidates without changing remote files."""
    command = r'''
echo DISK_BEFORE
df -B1 /root/autodl-tmp | tail -n 1
echo EXPERIMENT_BYTES
du -sb checkpoints/beat/* 2>/dev/null | sort -n
echo ROOT_VALIDATION_MODELS
for experiment in \
  beat_FM_aa_x0_aligned_sync_v2_root_smoke_v1 \
  beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1; do
  model="checkpoints/beat/$experiment/model"
  echo "EXPERIMENT=$experiment"
  if test -d "$model"; then
    find "$model" -maxdepth 1 -type f -name '*.tar' \
      -printf '%i %s %T@ %p\n' | sort -k4
  else
    echo MISSING
  fi
done
echo FAILED_BUILD_BYTES
du -sb .codex_failed_builds 2>/dev/null || true
find .codex_failed_builds -maxdepth 2 -mindepth 1 -printf '%y %s %p\n' \
  2>/dev/null | head -n 80 || true
echo PREFLIGHT_BYTES
du -sb .codex_preflight bvh_output/temporal_alignment_server_smoke \
  2>/dev/null || true
echo ACTIVE_PROCESSES
pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true
'''
    return remote.run(client, remote.environment(command), timeout=600)


def cleanup_expendable_artifacts(client) -> str:
    """Remove only audited smoke and regenerable temporary artifacts."""
    command = r'''
set -euo pipefail
if pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py'; then
  echo 'Refusing cleanup while a project process is active' >&2
  exit 12
fi
project=$(realpath .)
test "$project" = /root/autodl-tmp/DiffSHEG
smoke="$project/checkpoints/beat/beat_FM_aa_x0_aligned_sync_v2_root_smoke_v1"
failed="$project/.codex_failed_builds"
preflight="$project/.codex_preflight"
temporal_smoke="$project/bvh_output/temporal_alignment_server_smoke"
for target in "$smoke" "$failed" "$preflight" "$temporal_smoke"; do
  case "$target" in
    "$project"/*) ;;
    *) echo "Unsafe cleanup target: $target" >&2; exit 13 ;;
  esac
  if test -L "$target"; then
    echo "Refusing symlink cleanup target: $target" >&2
    exit 14
  fi
done
echo DISK_BEFORE
df -B1 /root/autodl-tmp | tail -n 1
echo REMOVING
du -sb "$smoke" "$failed" "$preflight" "$temporal_smoke" 2>/dev/null || true
rm -rf -- "$smoke" "$failed" "$preflight" "$temporal_smoke"
sync
echo DISK_AFTER
df -B1 /root/autodl-tmp | tail -n 1
echo PRESERVED_PILOT
find checkpoints/beat/beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/model \
  -maxdepth 1 -type f -name '*.tar' -printf '%s %f\n' | sort -k2
'''
    return remote.run(client, remote.environment(command), timeout=600)


def start_convergence_probe(client, wait_seconds: int) -> dict:
    """Resume the audited five-epoch pilot to epoch 19, never to 500."""
    pilot.configure_profile("pilot")
    checkpoint_audit = audit_training_checkpoint(client, "pilot")
    running = remote.run(
        client,
        "pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true",
    ).strip()
    if running:
        raise RuntimeError(f"Refusing convergence resume while active:\n{running}")
    remote.run(
        client,
        remote.environment(
            "test -s checkpoints/beat/"
            "beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/model/latest.tar"
        ),
    )
    cache_report = remote.validate_caches(client)
    failures = [
        f"{split}: {failure}"
        for split, item in cache_report.items()
        for failure in item["failures"]
    ]
    if failures:
        raise RuntimeError("Convergence cache audit failed: " + "; ".join(failures))
    local_hashes = {
        relative: remote.local_hash(relative) for relative in remote.CODE_FILES
    }
    remote_hash_values = remote.remote_hashes(client)
    mismatches = [
        relative for relative, digest in local_hashes.items()
        if remote_hash_values.get(relative) != digest
    ]
    if mismatches:
        raise RuntimeError(
            "Convergence code differs from local: " + ", ".join(mismatches)
        )
    free_output = remote.run(
        client,
        "df -B1 --output=avail /root/autodl-tmp | tail -n 1",
    ).strip()
    free_bytes = int(free_output)
    if free_bytes < 35 * 1024 ** 3:
        raise RuntimeError(
            f"Convergence resume requires at least 35 GiB free; found {free_bytes} bytes"
        )

    arguments = list(pilot.PILOT_TRAIN_ARGS)
    epochs_index = arguments.index("--num_epochs") + 1
    arguments[epochs_index] = "20"
    arguments.append("--resume")
    command = " ".join(shlex.quote(value) for value in arguments)
    marker = "CONVERGENCE_RESUME_TO_EPOCH_19_AT=$(date -Is)"
    launch = (
        "export OMP_NUM_THREADS=8; "
        f"echo {shlex.quote(marker)} >> {shlex.quote(remote.LOG_RELATIVE)}; "
        f"nohup {command} >> {shlex.quote(remote.LOG_RELATIVE)} 2>&1 < /dev/null & "
        "echo PID=$!"
    )
    launch_output = remote.run(client, remote.environment(launch))
    import time
    time.sleep(wait_seconds)
    snapshot = remote.status_snapshot(client)
    process_lines = "\n".join(
        line for line in snapshot.splitlines() if "runner.py" in line
    )
    if pilot.EXPERIMENT not in process_lines:
        raise RuntimeError(
            "Convergence process did not remain alive after launch:\n" + snapshot
        )
    return {
        "checkpoint_audit": checkpoint_audit,
        "cache_audit": cache_report,
        "code_hashes_match": True,
        "free_bytes_before": free_bytes,
        "target_total_epochs": 20,
        "launch": launch_output.strip(),
        "snapshot": snapshot,
    }


def shutdown_completed_server(client, *, experiment="beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1",
                              required=("ckpt_e009.tar", "ckpt_e014.tar", "ckpt_e019.tar",
                                        "latest.tar", "mse_best.tar", "pck_best.tar")) -> dict:
    """Power off an idle instance after the caller audits its completed experiment."""
    if not experiment or any(not (c.isalnum() or c in "_-") for c in experiment):
        raise ValueError("Invalid experiment name")
    running = remote.run(
        client,
        "pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true",
    ).strip()
    if running:
        raise RuntimeError(f"Refusing shutdown while project work is active:\n{running}")
    gpu_processes = remote.run(client, "nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader").strip()
    if gpu_processes:
        raise RuntimeError(f"Refusing shutdown while GPU processes are active:\n{gpu_processes}")
    model_root = f"checkpoints/beat/{experiment}/model"
    verify = " && ".join(
        f"test -s {shlex.quote(model_root + '/' + name)}" for name in required
    )
    remote.run(client, remote.environment(verify), timeout=120)
    free_bytes = int(remote.run(
        client,
        "df -B1 --output=avail /root/autodl-tmp | tail -n 1",
    ).strip())
    shutdown_binary = remote.run(client, "command -v shutdown").strip()
    if not shutdown_binary.startswith("/") or "\n" in shutdown_binary:
        raise RuntimeError(f"Cannot resolve shutdown command: {shutdown_binary!r}")
    remote.run(client, f"test -x {shlex.quote(shutdown_binary)}")
    shutdown_body = f"sleep 3; {shlex.quote(shutdown_binary)} -h now"
    schedule = remote.run(
        client,
        f"sync; nohup sh -c {shlex.quote(shutdown_body)} "
        ">/root/codex_completed_shutdown.log 2>&1 < /dev/null & "
        "echo SHUTDOWN_SCHEDULED",
        timeout=30,
    ).strip()
    if "SHUTDOWN_SCHEDULED" not in schedule:
        raise RuntimeError(f"Server did not acknowledge shutdown schedule: {schedule}")
    return {
        "active_project_processes": [],
        "required_checkpoints": list(required),
        "free_bytes_before_shutdown": free_bytes,
        "shutdown_scheduled": True,
    }


def inspect_sources(client) -> str:
    command = (
        "echo RAW_WIDTH; first=$(find data/BEAT/raw -type f -name '*.bvh' "
        "2>/dev/null | sort | head -n 1); echo FIRST=$first; "
        "if test -n \"$first\"; then awk 'seen==3 {print \"FIELDS=\" NF; exit} "
        "/^MOTION$/ {seen=1; next} seen {seen++}' \"$first\"; fi; "
        "echo FALLBACK_COUNTS; root=data/BEAT/beat_cache/beat_4english_15_141_sync_v1; "
        "for split in train val test; do for item in 'wave16k/*.npy' 'facial52/*.json' "
        "'sem/*.txt' 'bvh_rot/*.bvh'; do printf '%s_%s=' \"$split\" \"$item\"; "
        "find \"$root/$split/${item%/*}\" -maxdepth 1 -type f -name \"${item#*/}\" "
        "2>/dev/null | wc -l; done; done; "
        "echo MANIFEST_SUMMARY; python - <<'PY'\n"
        "import json, pathlib\n"
        "raw=next(pathlib.Path('data/BEAT/raw').rglob('*.bvh'))\n"
        "lines=raw.read_text(errors='replace').splitlines()\n"
        "motion=lines.index('MOTION')\n"
        "print('raw_motion_fields', len(lines[motion+3].split()))\n"
        "root=pathlib.Path('data/BEAT/beat_cache/beat_4english_15_141_sync_v1')\n"
        "for split in ('train','val'):\n"
        " p=root/split/'temporal_alignment_manifest.json'\n"
        " m=json.loads(p.read_text())\n"
        " print(split, m.get('clip_count'), m.get('gesture_layout'), m.get('manifest_id'))\n"
        "PY"
    )
    return remote.run(client, remote.environment(command), timeout=300)


def _digest_stream(handle) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def sync_code(client) -> dict:
    local_hashes = {}
    for relative in SYNC_FILES:
        with (LOCAL_ROOT / relative).open("rb") as handle:
            local_hashes[relative] = _digest_stream(handle)

    sftp = client.open_sftp()
    remote_hashes = {}
    existing = []
    try:
        for relative in SYNC_FILES:
            path = f"{remote.REMOTE_ROOT}/{relative}"
            try:
                with sftp.open(path, "rb") as handle:
                    remote_hashes[relative] = _digest_stream(handle)
                existing.append(relative)
            except FileNotFoundError:
                remote_hashes[relative] = None

        changed = [
            relative for relative in SYNC_FILES
            if remote_hashes[relative] != local_hashes[relative]
        ]
        if not changed:
            return {"changed": [], "backup": None, "verified": True}

        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_relative = f".codex_backups/{stamp}_root_motion_sync"
        backup_files = [relative for relative in changed if relative in existing]
        commands = [f"mkdir -p {shlex.quote(backup_relative)}"]
        for relative in backup_files:
            backup_target = f"{backup_relative}/{relative}"
            commands.append(f"mkdir -p {shlex.quote(str(pathlib.PurePosixPath(backup_target).parent))}")
            commands.append(
                f"cp -a -- {shlex.quote(relative)} {shlex.quote(backup_target)}"
            )
        remote.run(client, remote.environment("; ".join(commands)), timeout=180)

        for relative in changed:
            target = f"{remote.REMOTE_ROOT}/{relative}"
            parent = str(pathlib.PurePosixPath(target).parent)
            temporary = target + ".codex-upload.part"
            remote.run(client, f"mkdir -p {shlex.quote(parent)}")
            sftp.put(str(LOCAL_ROOT / relative), temporary)
            remote.run(
                client,
                f"chmod 0644 {shlex.quote(temporary)} && "
                f"mv -f -- {shlex.quote(temporary)} {shlex.quote(target)}",
            )

        verified = {}
        for relative in changed:
            with sftp.open(f"{remote.REMOTE_ROOT}/{relative}", "rb") as handle:
                verified[relative] = _digest_stream(handle) == local_hashes[relative]
        if not all(verified.values()):
            raise RuntimeError(f"Remote hash verification failed: {verified}")
        return {
            "changed": changed,
            "backup": backup_relative,
            "verified": True,
        }
    finally:
        sftp.close()


def preprocess_smoke(client) -> dict:
    command = r'''set -euo pipefail
mkdir -p .codex_preflight
target=$(mktemp -d .codex_preflight/sync_v2_XXXXXX)
python -u preprocess_beat.py \
  --output-root "$target" \
  --fallback-cache-root data/BEAT/beat_cache/beat_4english_15_141 \
  --split train \
  --limit 20 \
  --duration-mismatch-policy trim_motion_tail \
  --force
python - "$target" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
split = root / "train"
manifest = json.loads((split / "temporal_alignment_manifest.json").read_text())
sample = next((split / "bvh_rot").glob("*.bvh"))
first = next(line for line in sample.read_text().splitlines() if line.strip())
payload = {
    "preflight_root": str(root),
    "clip_count": manifest["clip_count"],
    "skipped_clip_count": manifest["skipped_clip_count"],
    "trimmed_clip_count": manifest["trimmed_clip_count"],
    "gesture_layout": manifest["gesture_layout"],
    "motion_width": len(first.split()),
    "axis_angle_stats": (split / "axis_angle_mean.npy").is_file(),
}
print("PREPROCESS_SMOKE=" + json.dumps(payload, sort_keys=True))
PY'''
    output = remote.run(client, remote.environment(command), timeout=900)
    marker = next(
        (line for line in reversed(output.splitlines()) if line.startswith("PREPROCESS_SMOKE=")),
        None,
    )
    if marker is None:
        raise RuntimeError(f"Preprocess smoke did not emit its audit marker:\n{output}")
    return {"preprocess_smoke": json.loads(marker.split("=", 1)[1])}


def inspect_hubert(client) -> dict:
    command = r'''set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python - <<'PY'
import json
import pathlib
import torch
from transformers import HubertModel, Wav2Vec2Processor

name = "facebook/hubert-large-ls960-ft"
Wav2Vec2Processor.from_pretrained(name, local_files_only=True)
model = HubertModel.from_pretrained(name, local_files_only=True)
payload = {
    "torch": torch.__version__,
    "cuda": torch.cuda.is_available(),
    "local_hubert_ready": True,
    "parameters": sum(parameter.numel() for parameter in model.parameters()),
}
root = pathlib.Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v1")
for split in ("train", "val"):
    feature_root = root / split / "aud_feat_cache" / "hubert_large_ls960_ft"
    payload[f"v1_{split}_feature_count"] = sum(1 for _ in feature_root.glob("*.npy"))
print("HUBERT_CHECK=" + json.dumps(payload, sort_keys=True))
PY'''
    output = remote.run(client, remote.environment(command), timeout=300)
    marker = next(
        (line for line in reversed(output.splitlines()) if line.startswith("HUBERT_CHECK=")),
        None,
    )
    if marker is None:
        raise RuntimeError(f"HuBERT check did not emit its audit marker:\n{output}")
    return {"hubert_check": json.loads(marker.split("=", 1)[1])}


def inspect_duration_contract(client) -> dict:
    command = r'''set -euo pipefail
python - <<'PY'
import json
import pathlib

root = pathlib.Path("data/BEAT/beat_cache/beat_4english_15_141_sync_v1")
source_root = pathlib.Path("data/BEAT/beat_cache/beat_4english_15_141")
payload = {"source_modalities": {}}
for split in ("train", "val"):
    payload["source_modalities"][split] = {
        "wave16k": sum(1 for _ in (source_root / split / "wave16k").glob("*.npy")),
        "facial52": sum(1 for _ in (source_root / split / "facial52").glob("*.json")),
        "sem": sum(1 for _ in (source_root / split / "sem").glob("*.txt")),
    }
for split in ("train", "val"):
    manifest = json.loads((root / split / "temporal_alignment_manifest.json").read_text())
    records = manifest["clips"]
    categories = {"audio_longest": 0, "motion_longest": 0, "facial_longest": 0}
    audio_overhangs = []
    motion_facial_deltas = []
    sample = None
    for record in records:
        durations = {
            name: float(record["source"][f"{name}_duration_seconds"])
            for name in ("audio", "motion", "facial")
        }
        longest = max(durations, key=durations.get)
        categories[f"{longest}_longest"] += 1
        audio_overhangs.append(durations["audio"] - min(durations["motion"], durations["facial"]))
        motion_facial_deltas.append(abs(durations["motion"] - durations["facial"]))
        if record.get("clip") == "1_wayne_0_118_118":
            sample = record
    payload[split] = {
        "clip_count": len(records),
        "longest_categories": categories,
        "audio_overhang_min": min(audio_overhangs),
        "audio_overhang_max": max(audio_overhangs),
        "motion_facial_delta_max": max(motion_facial_deltas),
        "clip_1_wayne_0_118_118": sample,
    }
print("DURATION_AUDIT=" + json.dumps(payload, sort_keys=True))
PY'''
    output = remote.run(client, remote.environment(command), timeout=300)
    marker = next(
        (line for line in reversed(output.splitlines()) if line.startswith("DURATION_AUDIT=")),
        None,
    )
    if marker is None:
        raise RuntimeError(f"Duration audit did not emit its marker:\n{output}")
    return {"duration_audit": json.loads(marker.split("=", 1)[1])}


def start_cache_build(client) -> dict:
    # The existing complete sync-v1 cache occupies about 32 GiB. Requiring
    # 60 GiB leaves ample headroom while avoiding a false refusal at 79.9 GiB.
    required_free_bytes = 60 * 1024 ** 3
    cache_name = pathlib.PurePosixPath(CACHE_ROOT_RELATIVE).name
    precheck = f'''set -euo pipefail
if test -e {shlex.quote(CACHE_ROOT_RELATIVE)}; then
  echo "Refusing to overwrite existing canonical cache: {CACHE_ROOT_RELATIVE}" >&2
  exit 31
fi
if test -e {shlex.quote(CACHE_BUILD_LOG_RELATIVE)}; then
  echo "Refusing to overwrite existing build log: {CACHE_BUILD_LOG_RELATIVE}" >&2
  exit 32
fi
if pgrep -af '[p]reprocess_beat.py|[b]uild_hubert_cache.py|[p]ython.*runner.py'; then
  echo "Another cache build is already active" >&2
  exit 33
fi
available=$(df --output=avail -B1 . | tail -n 1 | tr -d ' ')
if test "$available" -lt {required_free_bytes}; then
  echo "Insufficient free space: $available bytes" >&2
  exit 34
fi'''
    remote.run(client, remote.environment(precheck), timeout=180)

    pipeline = f'''set -euo pipefail
echo "PIPELINE_START=$(date -Is)"
python -u preprocess_beat.py \\
  --output-root {shlex.quote(CACHE_ROOT_RELATIVE)} \\
  --fallback-cache-root data/BEAT/beat_cache/beat_4english_15_141 \\
  --split train_val \\
  --duration-mismatch-policy trim_motion_tail \\
  --force
echo "PREPROCESS_COMPLETE=$(date -Is)"
python -u runner.py \\
  --dataset_name beat \\
  --beat_cache_name {shlex.quote(cache_name)} \\
  --n_poses 34 \\
  --mode prepare_cache \\
  --cache_splits train_val \\
  --rebuild_motion_cache \\
  --axis_angle True
echo "MOTION_CACHE_COMPLETE=$(date -Is)"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -u build_hubert_cache.py \\
  --split train \\
  --cache-root {shlex.quote(CACHE_ROOT_RELATIVE)} \\
  --batch-size 16
echo "HUBERT_TRAIN_COMPLETE=$(date -Is)"
python -u build_hubert_cache.py \\
  --split val \\
  --cache-root {shlex.quote(CACHE_ROOT_RELATIVE)} \\
  --batch-size 16
echo "PIPELINE_COMPLETE=$(date -Is)"'''
    launch = (
        f"{{ mkdir -p logs; nohup bash -c {shlex.quote(pipeline)} "
        f"> {shlex.quote(CACHE_BUILD_LOG_RELATIVE)} 2>&1 < /dev/null & "
        f"pid=$!; echo $pid > {shlex.quote(CACHE_BUILD_PID_RELATIVE)}; "
        'echo "CACHE_BUILD_PID=$pid"; }'
    )
    output = remote.run(client, remote.environment(launch), timeout=180)
    marker = next(
        (line for line in output.splitlines() if line.startswith("CACHE_BUILD_PID=")),
        None,
    )
    if marker is None:
        raise RuntimeError(f"Cache build did not emit a PID:\n{output}")
    pid = int(marker.split("=", 1)[1])
    return {
        "cache_build_pid": pid,
        "cache_root": CACHE_ROOT_RELATIVE,
        "cache_build_log": CACHE_BUILD_LOG_RELATIVE,
    }


def cache_build_status(client) -> dict:
    command = f'''set -u
echo PROCESS
pid=$(cat {shlex.quote(CACHE_BUILD_PID_RELATIVE)} 2>/dev/null || cat /root/{shlex.quote(CACHE_BUILD_PID_RELATIVE)} 2>/dev/null || true)
echo "PID=$pid"
if test -n "$pid" && kill -0 "$pid" 2>/dev/null; then echo RUNNING=1; else echo RUNNING=0; fi
pgrep -af '[p]reprocess_beat.py|[b]uild_hubert_cache.py|[r]unner.py.*prepare_cache' || true
echo GPU
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
echo DISK
df -h /root/autodl-tmp | tail -n 1
echo COUNTS
root={shlex.quote(CACHE_ROOT_RELATIVE)}
for split in train val; do
  printf '%s_bvh=' "$split"; if test -d "$root/$split/bvh_rot"; then find "$root/$split/bvh_rot" -maxdepth 1 -type f -name '*.bvh' | wc -l; else echo 0; fi
  printf '%s_hubert=' "$split"; if test -d "$root/$split/aud_feat_cache/hubert_large_ls960_ft"; then find "$root/$split/aud_feat_cache/hubert_large_ls960_ft" -maxdepth 1 -type f -name '*.npy' | wc -l; else echo 0; fi
done
echo MARKERS
grep -aE '^(PIPELINE|PREPROCESS|MOTION_CACHE|HUBERT_)' {shlex.quote(CACHE_BUILD_LOG_RELATIVE)} 2>/dev/null || true
echo LOG_TAIL
tail -n 35 {shlex.quote(CACHE_BUILD_LOG_RELATIVE)} 2>/dev/null || true'''
    return {"snapshot": remote.run(client, remote.environment(command), timeout=180)}


def archive_failed_cache_build(client) -> dict:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_relative = f".codex_failed_builds/{stamp}_sync_v2"
    command = f'''set -euo pipefail
if pgrep -af '[p]reprocess_beat.py|[b]uild_hubert_cache.py|[r]unner.py.*prepare_cache'; then
  echo "Refusing to archive an active cache build" >&2
  exit 41
fi
test -d {shlex.quote(CACHE_ROOT_RELATIVE)}
test -f {shlex.quote(CACHE_BUILD_LOG_RELATIVE)}
grep -aq 'Traceback' {shlex.quote(CACHE_BUILD_LOG_RELATIVE)}
if grep -aq '^PIPELINE_COMPLETE=' {shlex.quote(CACHE_BUILD_LOG_RELATIVE)}; then
  echo "Refusing to archive a completed pipeline" >&2
  exit 42
fi
mkdir -p {shlex.quote(archive_relative)}
mv -- {shlex.quote(CACHE_ROOT_RELATIVE)} {shlex.quote(archive_relative + "/cache")}
mv -- {shlex.quote(CACHE_BUILD_LOG_RELATIVE)} {shlex.quote(archive_relative + "/build.log")}
if test -f {shlex.quote(CACHE_BUILD_PID_RELATIVE)}; then
  mv -- {shlex.quote(CACHE_BUILD_PID_RELATIVE)} {shlex.quote(archive_relative + "/build.pid")}
fi
echo {shlex.quote("ARCHIVE=" + archive_relative)}'''
    output = remote.run(client, remote.environment(command), timeout=300)
    marker = next(
        (line for line in output.splitlines() if line.startswith("ARCHIVE=")), None
    )
    if marker is None:
        raise RuntimeError(f"Failed build archive did not emit its marker:\n{output}")
    return {"failed_build_archive": marker.split("=", 1)[1]}


def audit_training_checkpoint(client, profile: str) -> dict:
    cache_report = remote.validate_caches(client)
    if profile == "smoke":
        experiment = "beat_FM_aa_x0_aligned_sync_v2_root_smoke_v1"
        checkpoint_name = "latest.tar"
        expected_epoch = 0
        expected_epochs = 1
        expected_batch_size = 4
    else:
        experiment = "beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1"
        checkpoint_name = "ckpt_e004.tar"
        expected_epoch = 4
        expected_epochs = 5
        expected_batch_size = 256
    checkpoint = (
        f"checkpoints/beat/{experiment}/model/{checkpoint_name}"
    )
    script = f'''import json
import torch

checkpoint = torch.load({checkpoint!r}, map_location="cpu")
tensor_count = 0
tensor_values = 0
nonfinite = []

def walk(value, path="root"):
    global tensor_count, tensor_values
    if torch.is_tensor(value):
        tensor_count += 1
        tensor_values += value.numel()
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            nonfinite.append(path)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            walk(item, path + "." + str(key))
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            walk(item, path + f"[{{index}}]")

walk(checkpoint)
config = checkpoint.get("config", {{}})
fields = (
    "beat_cache_name", "n_poses", "flow_matching", "unidiffuser",
    "axis_angle", "fm_expression_condition", "fm_prefix_condition",
    "fm_prefix_frames", "fm_prefix_loss_free_only",
    "fm_prefix_unconditional_prob", "fm_prefix_context_noise_std",
    "fm_rotation_speed_limit_deg", "fm_rotation_smoothing_strength",
    "motion_cache_ids", "hubert_cache_bindings", "num_epochs", "batch_size",
)
payload = {{
    "epoch": checkpoint.get("ep"),
    "tensor_count": tensor_count,
    "tensor_values": tensor_values,
    "nonfinite": nonfinite[:20],
    "config": {{field: config.get(field) for field in fields}},
}}
print("SMOKE_CHECKPOINT_AUDIT=" + json.dumps(payload, sort_keys=True))'''
    output = remote.run(
        client,
        remote.environment("python -c " + shlex.quote(script)),
        timeout=300,
    )
    marker = next(
        (
            line for line in output.splitlines()
            if line.startswith("SMOKE_CHECKPOINT_AUDIT=")
        ),
        None,
    )
    if marker is None:
        raise RuntimeError(f"Smoke checkpoint audit returned no marker:\n{output}")
    payload = json.loads(marker.split("=", 1)[1])
    failures = []
    if payload["epoch"] != expected_epoch:
        failures.append(
            f"epoch={payload['epoch']!r}, expected {expected_epoch}"
        )
    if payload["tensor_count"] <= 0 or payload["tensor_values"] <= 0:
        failures.append("checkpoint contains no tensors")
    if payload["nonfinite"]:
        failures.append(f"non-finite tensors: {payload['nonfinite']}")
    config = payload["config"]
    expected = {
        "beat_cache_name": "beat_4english_15_141_sync_v2",
        "n_poses": 34,
        "flow_matching": True,
        "unidiffuser": True,
        "axis_angle": True,
        "fm_expression_condition": "x0",
        "fm_prefix_condition": True,
        "fm_prefix_frames": 24,
        "fm_prefix_loss_free_only": True,
        "fm_prefix_unconditional_prob": 0.2,
        "fm_prefix_context_noise_std": 0.02,
        "fm_rotation_speed_limit_deg": 0.0,
        "fm_rotation_smoothing_strength": 0.0,
        "num_epochs": expected_epochs,
        "batch_size": expected_batch_size,
    }
    failures.extend(
        f"{key}={config.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if config.get(key) != value
    )
    for split, item in cache_report.items():
        cache_id = item["motion_cache_id"]
        if (config.get("motion_cache_ids") or {}).get(split) != cache_id:
            failures.append(f"{split} motion cache binding mismatch")
        hubert = (config.get("hubert_cache_bindings") or {}).get(split) or {}
        if hubert.get("source_motion_cache_id") != cache_id:
            failures.append(f"{split} HuBERT binding mismatch")
    if failures:
        raise RuntimeError("Smoke checkpoint audit failed: " + "; ".join(failures))
    return {f"{profile}_checkpoint_audit": payload}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=(
            "inspect", "data", "links", "inventory", "sources", "sync-code",
            "preprocess-smoke", "hubert-check", "preflight", "start", "status",
            "details", "cache-start", "cache-status", "duration-audit",
            "cache-archive-failed", "smoke-audit", "pilot-audit",
            "space-audit", "cleanup-expendable", "convergence-start",
            "shutdown-completed"
        )
    )
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--wait-seconds", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment, _ = pilot.configure_profile(args.profile)
    client = connect(args.port)
    try:
        if args.action == "inspect":
            result = {"snapshot": inspect_server(client)}
        elif args.action == "data":
            result = {"snapshot": inspect_data(client)}
        elif args.action == "links":
            result = {"snapshot": inspect_links(client)}
        elif args.action == "inventory":
            result = {"snapshot": inspect_inventory(client)}
        elif args.action == "sources":
            result = {"snapshot": inspect_sources(client)}
        elif args.action == "sync-code":
            result = sync_code(client)
        elif args.action == "preprocess-smoke":
            result = preprocess_smoke(client)
        elif args.action == "hubert-check":
            result = inspect_hubert(client)
        elif args.action == "duration-audit":
            result = inspect_duration_contract(client)
        elif args.action == "cache-start":
            result = start_cache_build(client)
        elif args.action == "cache-status":
            result = cache_build_status(client)
        elif args.action == "cache-archive-failed":
            result = archive_failed_cache_build(client)
        elif args.action == "smoke-audit":
            result = audit_training_checkpoint(client, "smoke")
        elif args.action == "pilot-audit":
            result = audit_training_checkpoint(client, "pilot")
        elif args.action == "space-audit":
            result = {"space_audit": audit_reclaimable_space(client)}
        elif args.action == "cleanup-expendable":
            result = {"cleanup": cleanup_expendable_artifacts(client)}
        elif args.action == "convergence-start":
            result = start_convergence_probe(client, args.wait_seconds)
        elif args.action == "shutdown-completed":
            result = shutdown_completed_server(client)
        elif args.action == "preflight":
            result = remote.preflight(client)
        elif args.action == "start":
            result = remote.start(client, args.wait_seconds)
        elif args.action == "status":
            result = {"snapshot": remote.status_snapshot(client)}
        else:
            result = {"snapshot": remote.detailed_training_snapshot(client)}
    finally:
        client.close()
    print("ROOT_MOTION_SESSION=" + json.dumps({
        "profile": args.profile,
        "experiment": experiment,
        **result,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"{type(error).__name__}: {error}") from None
