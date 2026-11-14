"""One bounded v4 preparation -> smoke -> five-epoch pilot coordinator.

The password stays in process memory. No old cache/model is resumed or relabeled.
Remote jobs survive disconnects; the coordinator fails closed on any error.
If interrupted, inspect the stage before manually continuing; never rerun blindly.
"""

from __future__ import annotations

import argparse
import json
import shlex
import time

import server_root_motion_lookahead_pilot as lookahead
import server_root_motion_session as session

base = lookahead.base
remote = base.remote
CACHE = "beat_4english_15_141_sync_v3_principal_v4"
PILOT = "beat_FM_aa_principal_v4_lookahead4_pilot_v1"
SMOKE = "beat_FM_aa_principal_v4_lookahead4_smoke_v1"


def configure():
    remote.CACHE_NAME = CACHE
    base.CACHE_NAME = CACHE
    base.EXPERIMENT, base.SMOKE_EXPERIMENT = PILOT, SMOKE
    for attribute, name in (("PILOT_TRAIN_ARGS", PILOT), ("SMOKE_TRAIN_ARGS", SMOKE)):
        values = getattr(base, attribute)
        values = base._replace_value(values, "--name", name)
        values = base._replace_value(values, "--beat_cache_name", CACHE)
        setattr(base, attribute, values)
    session.CACHE_ROOT_RELATIVE = f"data/BEAT/beat_cache/{CACHE}"
    session.CACHE_BUILD_LOG_RELATIVE = f"logs/build_{CACHE}.log"
    session.CACHE_BUILD_PID_RELATIVE = f"logs/build_{CACHE}.pid"
    additional = ["assets/audit_aligned_beat_cache.py", "assets/analyze_full_validation_transitions.py", "smooth_adaptive.py"]
    additional += [str(path.relative_to(session.LOCAL_ROOT)).replace("\\", "/")
                   for path in (session.LOCAL_ROOT / "tests").rglob("*.py")]
    session.SYNC_FILES = tuple(dict.fromkeys(session.SYNC_FILES + tuple(additional)))
    remote.CODE_FILES = session.SYNC_FILES


def emit(stage, payload=None):
    print(json.dumps({"stage": stage, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "details": payload}, ensure_ascii=False), flush=True)


def no_active_jobs(client):
    active = remote.run(client, "pgrep -af '[p]ython.*runner.py|[p]reprocess_beat.py|[b]uild_hubert_cache.py' || true").strip()
    if active:
        raise RuntimeError("Refusing to modify or start alongside active jobs:\n" + active)


def checkpoint_audit(client, profile):
    name = SMOKE if profile == "smoke" else PILOT
    epoch = 0 if profile == "smoke" else 4
    count = 1 if profile == "smoke" else 5
    batch = 4 if profile == "smoke" else 256
    script = f'''import json, pathlib, torch
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint
root = pathlib.Path("data/BEAT/beat_cache/{CACHE}")
c = torch.load("checkpoints/beat/{name}/model/latest.tar", map_location="cpu")
assert c["ep"] == {epoch}, c["ep"]
cfg = c["config"]
validate_training_logic_checkpoint(cfg)
expected = {{"beat_cache_name": "{CACHE}", "num_epochs": {count}, "batch_size": {batch},
 "axis_angle": True, "fm_prefix_condition": True, "fm_prefix_frames": 20,
 "fm_future_lookahead_frames": 4, "fm_transition_blend": 0,
 "fm_rotation_speed_limit_deg": 0, "fm_rotation_smoothing_strength": 0,
 "fm_expression_condition": "x0", "validation_seed": 1234}}
for k,v in expected.items():
 assert cfg.get(k) == v, (k,cfg.get(k),v)
assert cfg["axis_angle_stats_id"] == validate_axis_angle_stats(root / "train")
for split in ("train", "val"):
 m = json.loads((root / split / "bvh_rot_cache_len34_stride10/motion_manifest.json").read_text())
 assert cfg["motion_cache_ids"][split] == m["cache_id"]
 assert cfg["hubert_cache_bindings"][split]["source_motion_cache_id"] == m["cache_id"]
def walk(v):
 if torch.is_tensor(v):
  assert not (v.is_floating_point() or v.is_complex()) or torch.isfinite(v).all(), "Nonfinite checkpoint"
 elif isinstance(v,dict):
  for x in v.values(): walk(x)
 elif isinstance(v,(list,tuple)):
  for x in v: walk(x)
walk(c)
print("CHECKPOINT_AUDIT_OK epoch=" + str(c["ep"]))
'''
    return remote.run(client, remote.environment("python -c " + shlex.quote(script)), timeout=300)


def audit_payloads(client):
    script = f'''import json, pathlib, pickle, lmdb, numpy as np
from utils.rotation_contract import validate_axis_angle_stats
root = pathlib.Path("data/BEAT/beat_cache/{CACHE}")
identity = validate_axis_angle_stats(root / "train")
for split, count in (("train",38468),("val",4609)):
 assert validate_axis_angle_stats(root / split) == identity, "Split statistics mismatch"
 env = lmdb.open(str(root / split / "bvh_rot_cache_len34_stride10"), readonly=True, lock=False)
 assert env.stat()["entries"] == count
 with env.begin() as txn:
  for i in range(count):
   sample = pickle.loads(txn.get(f"{{i:05d}}".encode()))
   assert len(sample) == 9
   for value in sample:
    a = np.asarray(value)
    if np.issubdtype(a.dtype, np.number): assert np.isfinite(a).all(), (split,i)
   assert np.asarray(sample[1]).reshape(34,-1).shape == (34,141)
   assert np.asarray(sample[4]).reshape(34,-1).shape == (34,51)
   feature = np.load(root / split / "aud_feat_cache/hubert_large_ls960_ft" / f"{{i:05d}}.npy", allow_pickle=False)
   assert feature.ndim == 2 and feature.shape[-1] == 1024 and np.isfinite(feature).all(), (split,i,"HuBERT")
 env.close()
 print("PAYLOAD_AUDIT_OK " + split + " " + str(count), flush=True)
'''
    return remote.run(client, remote.environment("python -c " + shlex.quote(script)), timeout=1800)


def wait_for_cache(client):
    deadline = time.monotonic() + 6 * 3600
    while time.monotonic() < deadline:
        text = remote.run(client, remote.environment(
            f"if grep -q '^PIPELINE_COMPLETE=' {session.CACHE_BUILD_LOG_RELATIVE}; then echo COMPLETE; "
            f"elif test -s {session.CACHE_BUILD_PID_RELATIVE}; then "
            f"ps -o stat= -p $(cat {session.CACHE_BUILD_PID_RELATIVE}); fi"
        )).strip()
        if text == "COMPLETE":
            return
        if not text or text.startswith("Z"):
            raise RuntimeError("Cache pipeline exited without successful completion; inspect build log")
        emit("cache_build_running")
        time.sleep(30)
    raise RuntimeError("Cache wait exceeded 6h; remote job left untouched, inspect manually")


def start_smoke(client):
    no_active_jobs(client)
    base.configure_profile("smoke")
    emit("smoke_preflight", remote.preflight(client))
    command = shlex.join(remote.TRAIN_ARGS)
    # A success marker is written only when the training command exits cleanly.
    body = f"export OMP_NUM_THREADS=8; {command} && echo PRINCIPAL_SMOKE_COMPLETE"
    launch = (f"nohup bash -c {shlex.quote(body)} > {shlex.quote(remote.LOG_RELATIVE)} "
              "2>&1 < /dev/null & echo PID=$!")
    output = remote.run(client, remote.environment(launch))
    emit("smoke_started", output)
    pid = int(next(line.split("=", 1)[1] for line in output.splitlines() if line.startswith("PID=")))
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        state = remote.run(client, remote.environment(
            f"if grep -q '^PRINCIPAL_SMOKE_COMPLETE$' {remote.LOG_RELATIVE}; then echo COMPLETE; "
            f"else ps -o stat= -p {pid}; fi"
        )).strip()
        if state == "COMPLETE":
            emit("smoke_audit", checkpoint_audit(client, "smoke"))
            return
        if not state or state.startswith("Z"):
            raise RuntimeError("Smoke exited without completion; pilot remains blocked")
        time.sleep(20)
    raise RuntimeError("Smoke exceeded 30min; process untouched, pilot blocked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "command"))
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    configure()
    if args.action == 'run':
        from utils.cache_versions import TRAINING_LOGIC_VERSION
        if TRAINING_LOGIC_VERSION != 4:
            raise RuntimeError('This archived v4 launcher cannot start a new training logic version; use a fresh bounded experiment name/config. Existing status remains read-only.')
    if args.action == "command":
        emit("plan", {"cache": CACHE, "smoke": base.SMOKE_TRAIN_ARGS, "pilot": base.PILOT_TRAIN_ARGS})
        return
    client = session.connect(args.port)
    client.get_transport().set_keepalive(30)
    try:
        if args.action == "status":
            emit("cache_status", session.cache_build_status(client))
            for profile in ("smoke", "pilot"):
                base.configure_profile(profile)
                emit(profile, remote.status_snapshot(client))
            return
        no_active_jobs(client)
        # Reject a second coordinator/new run before modifying any remote source.
        remote.run(client, remote.environment(
            f"test ! -e {session.CACHE_ROOT_RELATIVE} && "
            f"test ! -e {session.CACHE_BUILD_LOG_RELATIVE} && "
            f"test ! -e checkpoints/beat/{PILOT} && test ! -e checkpoints/beat/{SMOKE}"
        ))
        emit("code_sync", session.sync_code(client))
        emit("server_regressions", remote.run(client, remote.environment(
            "python -m tests.run_checks"), timeout=180))
        emit("hubert_ready", session.inspect_hubert(client))
        emit("cache_build_started", session.start_cache_build(client))
        wait_for_cache(client)
        no_active_jobs(client)
        emit("source_audit", remote.run(client, remote.environment(
            f"python assets/audit_aligned_beat_cache.py --cache-root {session.CACHE_ROOT_RELATIVE} "
            f"--output logs/audit_{CACHE}.json"), timeout=600))
        emit("cache_bindings", remote.validate_caches(client))
        emit("payload_audit", audit_payloads(client))
        start_smoke(client)
        no_active_jobs(client)
        base.configure_profile("pilot")
        emit("pilot_started", remote.start(client, wait_seconds=20))
        emit("coordinator_complete", "Five-epoch pilot only; quality validation and long training remain gated")
    finally:
        client.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit("FAILED_CLOSED", f"{type(error).__name__}: {error}")
        raise SystemExit(1) from None
