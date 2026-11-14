"""Bounded principal-v4 validation: 100 GT, rolling and teacher-prefix windows."""

import json
from pathlib import Path
import shlex
import time
import argparse

import server_principal_training as training
import server_root_motion_validation as validation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "bvh_output/root_motion_validation/principal_v4"
JOBS = (("sequential", True, "principal_v4_e4_gt_20260922"),
        ("sequential", False, "principal_v4_e4_pure_20260922"),
        ("teacher_forced", False, "principal_v4_e4_teacher_20260922"))


def configure():
    training.configure()
    validation.EXPERIMENT = training.PILOT
    validation.CACHE_NAME = training.CACHE
    validation.TRAIN_WRAPPER = training.base
    validation.PREFIX_FRAMES = 20
    validation.COMMIT_FRAMES = 10
    validation.LOOKAHEAD_FRAMES = 4
    validation.LOCAL_METADATA_ROOT = OUTPUT / "metadata"


def emit(event, data):
    print(json.dumps({"event": event, "data": data}, ensure_ascii=False), flush=True)


def run_job(client, protocol, gt, tag, resume=False):
    validation.configure_base(protocol, "ckpt_e004.tar")
    base = validation.base
    result = base.result_relative(tag, output_gt=gt)
    log = base.log_relative(tag)
    # Each path is a fresh, uniquely named artifact; retries require inspection.
    exists = training.remote.run(client, base.environment(
        f"if test -e {shlex.quote(result)} || test -e {shlex.quote(log)}; then echo EXISTS; fi")).strip()
    if exists and not resume:
        raise RuntimeError("Existing validation artifact; inspect then use --resume to collect, never overwrite")
    arguments = base.build_args(blend=0, tag=tag,
                               ranges=validation.PREFLIGHT_RANGES, output_gt=gt)
    arguments.extend(("--seed", "1234"))
    body = "export OMP_NUM_THREADS=8; " + shlex.join(arguments) + " && echo PRINCIPAL_VALIDATION_COMPLETE"
    if not exists:
        training.no_active_jobs(client)
        output = training.remote.run(client, base.environment(
            "{ " + f"nohup bash -c {shlex.quote(body)} > {shlex.quote(log)} 2>&1 < /dev/null & echo PID=$!; " + "}"))
        pid = int(next(line.split("=", 1)[1] for line in output.splitlines() if line.startswith("PID=")))
        emit("started", {"tag": tag, "pid": pid, "result": result, "log": log})
    else:
        emit("collect_existing_only", tag)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        state = training.remote.run(client, base.environment(
            f"if grep -q '^PRINCIPAL_VALIDATION_COMPLETE$' {shlex.quote(log)}; then echo COMPLETE; "
            f"elif pgrep -f {shlex.quote('[p]ython.*--test_result_tag ' + tag)} > /dev/null; then echo RUNNING; fi")).strip()
        if state == "COMPLETE":
            break
        if not state or state.startswith("Z"):
            raise RuntimeError(f"Validation failed: {log}")
        emit("running", tag)
        time.sleep(20)
    else:
        raise RuntimeError("Validation wait exceeded 30min; process left untouched")
    counts = training.remote.run(client, base.environment(
        f"for d in gesture expression audio; do find {shlex.quote(result)}/$d -maxdepth 1 -type f | wc -l; done"
    )).splitlines()
    if counts != ["100", "100", "100"]:
        raise RuntimeError(f"Incorrect output counts: {counts}")
    recorded = json.loads((OUTPUT / "download.json").read_text()) if (OUTPUT / "download.json").exists() else []
    local_root = ROOT / result
    complete_local = any(item["root"] == result for item in recorded) and all(
        len(list((local_root / kind).glob(suffix))) == 100
        for kind, suffix in (("gesture","*.npy"),("expression","*.npy"),("audio","*.wav")))
    if not complete_local:
        base.download(client, tag=tag, output_gt=gt)
    else:
        emit("already_downloaded", tag)
    return {"protocol": protocol, "gt": gt, "tag": tag, "root": result, "log": log, "counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--resume", action="store_true", help="Collect existing completed/running jobs without restarting them")
    parser.add_argument("--paired-teacher", action="store_true", help="Only rerun the RNG-neutral GT-prefix diagnostic after preserving the initial comparison")
    args = parser.parse_args()
    configure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "download.json").exists() and not (args.resume or args.paired_teacher):
        raise RuntimeError("Completed validation already exists; inspect instead of rerunning")
    client = training.session.connect(args.port)
    client.get_transport().set_keepalive(30)
    try:
        if args.paired_teacher:
            training.no_active_jobs(client)
            emit("diagnostic_code_sync", training.session.sync_code(client))
            emit("diagnostic_rng_test", training.remote.run(client, training.remote.environment(
                "python -m unittest tests.regression.continuity_followup_checks.DiagnosticPrefixRngTests")))
        if not args.resume:
            training.no_active_jobs(client)
        emit("pilot_checkpoint", training.checkpoint_audit(client, "pilot"))
        remote_hashes = training.remote.remote_hashes(client)
        mismatches = [name for name in training.remote.CODE_FILES
                      if remote_hashes.get(name) != training.remote.local_hash(name)]
        if mismatches:
            raise RuntimeError(f"Code mismatch: {mismatches}")
        validation.configure_base("sequential", "ckpt_e004.tar")
        validation.audit(client, "ckpt_e004.tar")
        validation.download_metadata(client)
        if args.paired_teacher:
            jobs = json.loads((OUTPUT / "download.json").read_text())
            if len(jobs) != 3:
                raise RuntimeError("Initial bounded comparison must finish before paired diagnostic")
            archive = OUTPUT / "download_unpaired.json"
            if not archive.exists():
                archive.write_text(json.dumps(jobs,indent=2),encoding="utf-8")
            jobs[2] = run_job(client,"teacher_forced",False,"principal_v4_e4_teacher_paired_20260922",resume=args.resume)
            (OUTPUT / "download.json").write_text(json.dumps(jobs,indent=2),encoding="utf-8")
            emit("PAIRED_TEACHER_COMPLETE",jobs[2])
            return
        jobs = []
        for job in JOBS:
            result = run_job(client, *job, resume=args.resume)
            jobs.append(result)
            (OUTPUT / "download.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        emit("COMPLETE", jobs)
    finally:
        client.close()


if __name__ == "__main__":
    main()
