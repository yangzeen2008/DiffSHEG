"""Run the audited zero-update full-parameter gate at 24, then at most 32 steps."""

import hashlib
import json
from pathlib import Path

import probe_v5_full_parameter_sampler as base


def main():
    base.OUT = base.BASE / "full_parameter_sampler_memory_gate_v3_24_32.json"
    base.STEPS = (24, 32)
    base.main()
    report = json.loads(base.OUT.read_text(encoding="utf-8"))
    assert report["rows"] and report["rows"][0]["rk4_steps"] == 24
    assert all(row["rk4_steps"] in (24, 32) for row in report["rows"])
    report["extension_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["extension_of"] = "full_parameter_sampler_memory_gate_v2_8_16.json"
    base.OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
