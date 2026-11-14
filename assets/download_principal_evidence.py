"""Preserve the exact evaluated checkpoint and its v4 normalization evidence."""

import json
from pathlib import Path
import shlex

import server_principal_training as training
import download_checkpoint_resume as downloader


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    training.configure()
    root = Path(__file__).resolve().parents[1]
    evidence = root / "bvh_output/root_motion_validation/principal_v4"
    client = training.session.connect(args.port)
    relative = f"checkpoints/beat/{training.PILOT}/model/ckpt_e004.tar"
    try:
        digest = training.remote.run(client, training.remote.environment(
            "sha256sum " + shlex.quote(relative))).split()[0]
        downloader.REMOTE_PATH = f"{training.remote.REMOTE_ROOT}/{relative}"
        downloader.LOCAL_PATH = root / relative
        downloader.EXPECTED_SHA256 = digest
        downloader.CURRENT_SSH_PORT = args.port
        downloader.load_connection_config = training.remote.load_connection_config
        if downloader.LOCAL_PATH.exists():
            if downloader.sha256(downloader.LOCAL_PATH) != digest:
                raise RuntimeError("Existing local checkpoint differs; no overwrite")
        else:
            downloader.main()
        sftp = client.open_sftp()
        try:
            pairs = [(f"checkpoints/beat/{training.PILOT}/opt.txt", root / f"checkpoints/beat/{training.PILOT}/opt.txt"),
                     (f"logs/train_{training.PILOT}.log", root / f"logs/train_{training.PILOT}.log"),
                     (f"logs/build_{training.CACHE}.log", root / f"logs/build_{training.CACHE}.log")]
            for name in ("axis_angle_stats_manifest.json", "facial52/json_mean.npy", "facial52/json_std.npy",
                         "aud_feat_cache/hubert_large_ls960_ft/manifest.json"):
                pairs.append((f"data/BEAT/beat_cache/{training.CACHE}/train/{name}", evidence / "metadata/train" / name))
            for remote_path,local_path in pairs:
                local_path.parent.mkdir(parents=True,exist_ok=True)
                partial=local_path.with_suffix(local_path.suffix+".part")
                sftp.get(f"{training.remote.REMOTE_ROOT}/{remote_path}",str(partial))
                partial.replace(local_path)
        finally:
            sftp.close()
        report={"checkpoint":relative,"sha256":digest,"bytes":downloader.LOCAL_PATH.stat().st_size,
                "remote_local_hash_match":True}
        (evidence / "checkpoint_download.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report),flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
