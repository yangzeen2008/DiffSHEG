"""Run the frozen E-055 zero-update core at preregistered 16/32 RK4 steps."""

import hashlib
import json
from pathlib import Path

import probe_v5_activation_recompute as core


def main():
    core.OUT = core.BASE / "activation_recompute_equivalence_v3_16_32.json"
    core.STEPS = (16, 32)
    core.main()
    result = json.loads(core.OUT.read_text(encoding="utf-8"))
    result["extension_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["limitations"] = [
        "One train continuation window and one temporary squared-output objective.",
        "Activation rematerialization equality at up to 32 steps is not RK4/50 or four-window proof.",
        "No Adam moments or batch>1 memory included.",
    ]
    core.OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
