"""Archive completed validation evidence; optionally power off the audited idle instance."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import socket
import time

import server_principal_training as training

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--shutdown", action="store_true", help="Requires prior explicit user authorization")
    args = parser.parse_args()
    training.configure()
    paired = json.loads((OUT / "paired_rng_check.json").read_text())
    if max(paired.values()) > 1e-6:
        raise RuntimeError("Paired diagnostic is not verified")
    jobs = json.loads((OUT / "download.json").read_text())
    if len(jobs) != 3 or "teacher_paired" not in jobs[2]["tag"]:
        raise RuntimeError("Final validation ledger incomplete")
    for job in jobs:
        for kind, suffix in (("gesture","*.npy"),("expression","*.npy"),("audio","*.wav")):
            if len(list((ROOT / job["root"] / kind).glob(suffix))) != 100:
                raise RuntimeError("Missing local validation outputs")
    checkpoint = json.loads((OUT / "checkpoint_download.json").read_text())
    digest = hashlib.sha256()
    with (ROOT / checkpoint["checkpoint"]).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    local_hash = digest.hexdigest()
    if local_hash != checkpoint["sha256"] or not checkpoint["remote_local_hash_match"]:
        raise RuntimeError("Local evaluated checkpoint backup is not intact")
    client = training.session.connect(args.port)
    result = {"time_local":time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "experiment":training.PILOT,"checkpoint_sha256":local_hash,"logs":[]}
    try:
        training.no_active_jobs(client)
        result["snapshot"] = training.session.inspect_server(client)
        print(result["snapshot"],flush=True)
        result["checkpoint_audit"] = training.checkpoint_audit(client,"pilot")
        old_jobs = json.loads((OUT / "download_unpaired.json").read_text())
        log_names = sorted({j["log"] for j in jobs + old_jobs})
        sftp = client.open_sftp()
        try:
            for name in log_names:
                training.remote.run(client,training.remote.environment(
                    f"grep -q '^PRINCIPAL_VALIDATION_COMPLETE$' {shlex.quote(name)}"))
                local = ROOT / name
                local.parent.mkdir(parents=True,exist_ok=True)
                sftp.get(training.remote.REMOTE_ROOT + "/" + name,str(local))
                result["logs"].append(name)
        finally:
            sftp.close()
        # Persist verified evidence before any optional power-off action.
        (OUT / "server_finalization.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        if args.shutdown:
            result["shutdown"] = training.session.shutdown_completed_server(client,
                experiment=training.PILOT,
                required=("ckpt_e004.tar","latest.tar","mse_best.tar","pck_best.tar"))
    finally:
        client.close()
    if args.shutdown:
        time.sleep(8)
        try:
            with socket.create_connection((training.session.HOST,args.port),timeout=8) as probe:
                probe.settimeout(8)
                result["ssh_banner_after_shutdown"] = probe.recv(100).decode("ascii",errors="replace")
        except OSError as error:
            result["ssh_probe_after_shutdown"] = type(error).__name__
        result["billing_state"] = "not verified through provider console"
    (OUT / "server_finalization.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    main()
