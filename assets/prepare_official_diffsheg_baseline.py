"""Fetch only the BEAT member of the public release; freeze upstream source/stats.

No training, evaluation dataset access, or current workspace source replacement.
The generated ZIP is a subset container; its payload and CRC are from the release.
"""
import hashlib
import io
import json
import struct
import subprocess
import tarfile
import time
import zipfile
from html.parser import HTMLParser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
REV = "3ebf3058f48cba3da9146afb7623e9ec1ab9e9a5"
FILE_ID = "1JPoMOcGDrvkFt7QbN6sEyYAPOOWkVN0h"
DEST = ROOT / "archives/downloads/official_diffsheg"
REPORT = ROOT / "bvh_output/official_diffsheg/baseline_v1"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action, self.params = None, {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.action = attrs.get("action")
        if tag == "input" and attrs.get("name"):
            self.params[attrs["name"]] = attrs.get("value", "")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", REV], cwd=ROOT
    ).decode().splitlines()
    # A source artifact, not a new Git checkout. Only .py and named entry files.
    selected = [p for p in files if p.endswith(".py") and p.startswith(
        ("models/", "options/", "trainers/", "datasets/", "utils/"))]
    selected += ["runner.py", "inference_custom_audio_beat.sh", "README.md"]
    head_response = requests.get("https://api.github.com/repos/JeremyCJM/DiffSHEG/commits/main", timeout=45)
    head_response.raise_for_status()
    remote_head = head_response.json()["sha"]
    if remote_head != REV:
        raise RuntimeError("Upstream HEAD changed; review before preparing a different baseline")
    manifest = {"upstream_revision": REV, "source_files": {}, "stats_files": {},
                "public_release_id": FILE_ID, "remote_head_verified": remote_head}
    for name in selected:
        content = subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT)
        path = DEST / "source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != content:
            raise RuntimeError(f"Existing snapshot changed: {name}")
        path.write_bytes(content)
        manifest["source_files"][name] = hashlib.sha256(content).hexdigest()
    content = subprocess.check_output(["git", "show", f"{REV}:assets/data.tar.gz"], cwd=ROOT)
    manifest["official_stats_archive_sha256"] = hashlib.sha256(content).hexdigest()
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as tar:
        for item in tar.getmembers():
            if not item.isfile() or not item.name.endswith(".npy"):
                continue
            path = (DEST / "stats" / item.name).resolve()
            path.relative_to((DEST / "stats").resolve())
            payload = tar.extractfile(item).read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            manifest["stats_files"][item.name] = hashlib.sha256(payload).hexdigest()
    session = requests.Session()
    form = DownloadForm()
    response = session.get("https://drive.google.com/uc", params={"export": "download", "id": FILE_ID}, timeout=45)
    response.raise_for_status()
    form.feed(response.text)
    if form.action != "https://drive.usercontent.google.com/download":
        raise RuntimeError("Unexpected public download form")
    with session.get(form.action, params=form.params, stream=True, timeout=60) as response:
        response.raise_for_status()
        size = int(response.headers["Content-Length"])
    if not 1_000_000_000 < size < 10_000_000_000:
        raise RuntimeError(f"Unexpected archive size {size}")

    def read_range(start, end):
        r = session.get(form.action, params=form.params, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
        if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
            raise RuntimeError("Server did not honor exact byte range")
        if len(r.content) != end - start + 1:
            raise RuntimeError("Truncated byte range")
        return r.content

    tail_start = size - 131072
    tail = read_range(tail_start, size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    fields = struct.unpack_from("<4s4H2LH", tail, eocd)
    cd_size, cd_offset = fields[5:7]
    central = tail[cd_offset-tail_start:cd_offset-tail_start+cd_size]
    entries, position = [], 0
    while position < len(central):
        assert central[position:position+4] == b"PK\x01\x02"
        n, x, c = struct.unpack_from("<HHH", central, position+28)
        entry = central[position:position+46+n+x+c]
        name = entry[46:46+n].decode("utf-8")
        entries.append((name, entry))
        position += len(entry)
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        infos = z.infolist()
        beat = [q for q in infos if q.filename.startswith("checkpoints/beat_")]
        payloads = [q for q in beat if not q.is_dir()]
        assert len(payloads) == 1 and payloads[0].filename.endswith("/fgd_best.tar")
        prefix_end = min(q.header_offset + tail_start for q in infos if not q.filename.startswith("checkpoints/beat_"))
        manifest["release_size"] = size
        manifest["checkpoint_member"] = {"name": payloads[0].filename,
            "uncompressed_bytes": payloads[0].file_size, "compressed_bytes": payloads[0].compress_size,
            "zip_crc32": f"{payloads[0].CRC:08x}", "compression_method": payloads[0].compress_type}
    archive = DEST / "official_beat_subset.zip"
    if not archive.exists():
        part = DEST / "official_beat_prefix.part"
        offset = part.stat().st_size if part.exists() else 0
        if offset > prefix_end:
            raise RuntimeError("Partial download exceeds selected member")
        started = time.monotonic()
        with part.open("ab") as out:
            while offset < prefix_end:
                if time.monotonic() - started > 900:
                    raise RuntimeError("15 minute download budget reached; partial file is resumable")
                end = min(offset + (32 << 20), prefix_end) - 1
                for attempt in range(3):
                    try:
                        chunk = read_range(offset, end)
                        break
                    except requests.RequestException:
                        if attempt == 2:
                            raise
                out.write(chunk)
                out.flush()
                offset = end + 1
                print(f"BEAT download {offset}/{prefix_end} bytes", flush=True)
            subset_cd = b"".join(e for name, e in entries if name.startswith("checkpoints/beat_"))
            out.write(subset_cd)
            out.write(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, len(beat), len(beat), len(subset_cd), prefix_end, 0))
        part.rename(archive)
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == {q.filename for q in beat}
        for q in z.infolist():
            expected = next(p for p in beat if p.filename == q.filename)
            assert (q.CRC, q.file_size, q.compress_size) == (expected.CRC, expected.file_size, expected.compress_size)
    manifest["subset_zip_sha256"] = sha(archive)
    manifest["subset_container_note"] = "Only BEAT ZIP members; original compressed payload, central entries and CRC; new EOCD. Not the full-release ZIP hash."
    manifest["downloaded_prefix_bytes"] = prefix_end
    manifest["status"] = "downloaded_not_yet_extracted_or_inferred"
    (REPORT / "preparation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "archive": str(archive), "source_count": len(selected)}), flush=True)


if __name__ == "__main__":
    main()
