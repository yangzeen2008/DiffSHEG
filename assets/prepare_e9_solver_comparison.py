"""Prepare E167 read-only evidence; default only validates an existing protocol."""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e9_solver_comparison_contract as c


def build_protocol(root=c.ROOT):
    historical = c.read_json(c.relative_path(c.INPUT_PATHS["historical_protocol"], root))
    history = historical["production_source_hashes"]
    sources = {rel: c.sha256_file(c.relative_path(rel, root))
               for rel in sorted(set(history) | set(c.E167_SOURCES) | set(c.EXTRA_SOURCES))}
    names = c.expected_names(root)
    inputs = {name: c.binding(rel, root) for name, rel in c.INPUT_PATHS.items() if name != "checkpoint"}
    # Validation below streams the checkpoint exactly once. Record its expected
    # historical identity here without deserializing or hashing it twice.
    inputs["checkpoint"] = {"path": c.CHECKPOINT_REL,
                            "sha256": c.HISTORICAL_IDENTITY["checkpoint_sha256"],
                            "bytes": c.relative_path(c.CHECKPOINT_REL, root).stat().st_size}
    return {
        "schema": c.SCHEMA, "experiment": "E-167", "status": "CPU_ONLY_PREPARED_NOT_EXECUTABLE",
        "output_dir": c.OUT_REL, "execution_ready": False, "target_preflight": None,
        "inputs": inputs,
        "source_hashes": sources, "historical_source_hashes": copy.deepcopy(history),
        "source_drift": [{"path": rel, "historical_sha256": history[rel], "current_sha256": sources[rel]}
                         for rel in sorted(history) if history[rel] != sources[rel]],
        "historical_identity": copy.deepcopy(c.HISTORICAL_IDENTITY), "clips": copy.deepcopy(c.CLIPS),
        "seeds": list(c.SEEDS), "steps": list(c.STEPS), "sequence": copy.deepcopy(c.SEQUENCE),
        "timing": copy.deepcopy(c.TIMING), "resource_caps": copy.deepcopy(c.RESOURCE_CAPS),
        "conditions": copy.deepcopy(c.CONDITIONS), "boundaries": copy.deepcopy(c.BOUNDARIES),
        "metrics_cpu_resource_caps": copy.deepcopy(c.METRICS_CPU_RESOURCE_CAPS),
        "joint_names": names[0], "facial_names": names[1], "metric_support": c.metric_support(),
        "preparation_environment": {"python": platform.python_version(), "numpy": np.__version__,
                                    "platform": platform.platform(), "target_gpu_verified": False},
    }


def write_protocol(root=c.ROOT):
    out = c.relative_path(c.OUT_REL, root)
    path = out / "protocol.json"
    c.require(not path.exists(), "Preserve existing E167 protocol; never overwrite")
    protocol = build_protocol(root)
    c.validate_structure(protocol, root)
    # Validate before publication using an exclusive temporary file. This only
    # hashes the checkpoint and reads already-open NumPy input evidence.
    out.mkdir(parents=True, exist_ok=True)
    pending = out / "protocol.preparing.json"
    with pending.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(protocol, handle, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        c.validate_protocol(pending, root)
        # x mode prevents a concurrent writer from replacing the destination.
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(pending.read_text(encoding="utf-8"))
    except Exception:
        # Preserve the pending artifact as failure evidence; never remove data.
        raise
    else:
        pending.unlink()
    return protocol, path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=c.ROOT / c.OUT_REL / "protocol.json")
    parser.add_argument("--write-protocol", action="store_true")
    args = parser.parse_args(argv)
    if args.write_protocol:
        c.require(args.protocol.resolve() == (c.ROOT / c.OUT_REL / "protocol.json").resolve(), "fixed prepare output path")
        protocol, path = write_protocol()
    else:
        path = args.protocol
        protocol = c.validate_protocol(path)
    print(json.dumps({"status": "CPU_PROTOCOL_PREPARED" if args.write_protocol else "CPU_PROTOCOL_VALIDATED",
                      "protocol": str(path), "schema": protocol["schema"],
                      "source_drift_count": len(protocol["source_drift"]), "checkpoint_loaded": False,
                      "framework_imported": "torch" in sys.modules, "execution_ready": protocol["execution_ready"],
                      "gpu_executed": False, "optimizer_updates": 0}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
