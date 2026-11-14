"""CPU controls for E171's independent original-batch4 contract."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from assets import e9_batch4_cost_probe_contract_v1 as contract


def main():
    started = time.monotonic()
    protocol = contract.make_protocol()
    assert protocol["execution_ready"] is False and protocol["target_preflight"] is None and protocol["ready_context_bindings"] is None
    assert len(protocol["source_hashes"]) == 88 and len(protocol["expanded_source_bindings"]) == 37
    assert not (ROOT / contract.OUT_REL / "runtime").exists()
    checks = [{"name": "actual_CPU_default88sources37inputs_unready_no_runtime", "passed": True}]

    def rejected_protocol(name, transform, **kwargs):
        value = copy.deepcopy(protocol)
        transform(value)
        try:
            contract.validate_protocol(value, verify_files=False, **kwargs)
        except (ValueError, KeyError) as error:
            checks.append({"name": name, "passed": True, "rejection": str(error)})
            return
        raise AssertionError("Invalid protocol accepted: " + name)

    rejected_protocol("CPU_unready_execution_denied", lambda value: None, require_ready=True)
    rejected_protocol("old_batch2_scope_denied", lambda value: value.update(schema="e9_single_window_cost_probe_v2"))
    rejected_protocol("old_batch2_shape_denied", lambda value: value["spec"].update(shape=[2, 34, 192]))
    rejected_protocol("batch_permutation_denied", lambda value: value["clips"].reverse())
    rejected_protocol("old7770_firstwindow_hash_denied", lambda value: value["spec"].update(expected_output_raw_sha256="7770739533a1b1547dd92685c6f33c8b58d6737b83e9c238445c8cf92b829e6d"))
    rejected_protocol("changed_seed_denied", lambda value: value["spec"].update(seed=244123))
    rejected_protocol("history_or_warmup_denied", lambda value: value["spec"].update(prefix=[0, 20], warmups=1))
    rejected_protocol("calls201_denied", lambda value: value["resource_caps"].update(field_calls=201))
    rejected_protocol("wall121_denied", lambda value: value["resource_caps"].update(wall_seconds=121))
    rejected_protocol("expanded_export_cap_denied", lambda value: value["resource_caps"].update(raw_export_bytes=64 << 20))
    rejected_protocol("training_admission_denied", lambda value: value["spec"].update(training_authorized=True))
    rejected_protocol("packet_missing_archive_denied", lambda value: value["input_bindings"].pop("expanded_e9_archive"))
    rejected_protocol("packet_redirect_denied", lambda value: value["input_bindings"]["expanded_inputs"].update(path="other/inputs.npz"))
    rejected_protocol("E170_37_input_missing_denied", lambda value: value["expanded_source_bindings"].pop(next(iter(value["expanded_source_bindings"]))))
    rejected_protocol("frozen_E9_checkpoint_identity_denied", lambda value: value["backend_identity_protocol"]["historical_identity"].update(checkpoint_sha256="0" * 64))
    rejected_protocol("extra_unbound_source_denied", lambda value: value["source_hashes"].update({"assets/unbound.py": "0" * 64}))
    rejected_protocol("freshproof_in_CPU_protocol_denied", lambda value: value.update(ready_context_bindings={}))
    rejected_protocol("fake_ready_without_target_denied", lambda value: value.update(execution_ready=True, status="FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"))
    backend_ready = contract.read_json(ROOT / contract.READY_CONTEXT_PATHS["target_protocol"])
    value = copy.deepcopy(protocol)
    value["backend_identity_protocol"] = backend_ready
    value["target_preflight"] = copy.deepcopy(backend_ready["target_preflight"])
    value["execution_ready"] = True
    value["status"] = "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"
    value["backend_identity_protocol"]["target_preflight"]["owned_process_stop_proof"]["path"] = "logs/e167_solver_comparison_cost_probe_v2_20261011/owned_process_stop_proof_v1.json"
    value["target_preflight"] = copy.deepcopy(value["backend_identity_protocol"]["target_preflight"])
    try:
        contract.validate_protocol(value, verify_files=False)
    except ValueError as error:
        checks.append({"name": "old_scope_targetproof_denied_before_target_content", "passed": True, "rejection": str(error)})
    else:
        raise AssertionError("Old target proof scope accepted")

    bank4, archive4 = contract.load_bank(protocol)
    stats = {key: np.load(ROOT / protocol["backend_identity_protocol"]["inputs"][key]["path"], allow_pickle=False)
             for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    assert bank4["mel"].shape == (4, 16, 34, 128) and bank4["hubert"].shape == (4, 16, 34, 1024)
    assert contract.raw_sha256(archive4["seed144123"][:, 0]) == contract.EXPECTED_RAW_SHA
    checks.append({"name": "actual_full6_validation_then_original4_conditions_archive_load", "passed": True})

    def rejected_arrays(name, bank=bank4, archive=archive4):
        try:
            contract.validate_arrays(bank, archive, stats, batch=4)
        except ValueError as error:
            checks.append({"name": name, "passed": True, "rejection": str(error)})
            return
        raise AssertionError("Invalid arrays accepted: " + name)

    broken = dict(bank4); broken["speaker"] = bank4["speaker"][[1, 0, 2, 3]].copy()
    rejected_arrays("speaker_permutation", bank=broken)
    broken = dict(bank4); broken["hubert"] = bank4["hubert"].astype(np.float64)
    rejected_arrays("hubert_precision_change", bank=broken)
    broken = dict(bank4); broken["mel"] = bank4["mel"].copy(); broken["mel"][0, 0, 0, 0] = np.nan
    rejected_arrays("nonfinite_condition", bank=broken)
    broken = dict(bank4); broken["target"] = bank4["target"].copy(); broken["target"][0, 1, 0, 0] += 1
    rejected_arrays("target34_overlap_broken", bank=broken)
    broken = dict(bank4); broken["target_joined"] = bank4["target_joined"].copy(); broken["target_joined"][0, 0, 0] += 1
    rejected_arrays("target184_join_broken", bank=broken)
    broken = dict(bank4); broken["face_std"] = bank4["face_std"].copy(); broken["face_std"][0] *= 2
    rejected_arrays("statistics_drift", bank=broken)
    broken = dict(bank4); broken["raw_gt_axis_angle"] = bank4["raw_gt_axis_angle"].copy(); broken["raw_gt_axis_angle"][0, 0, 0] += .1
    rejected_arrays("physical_GT_rotation_mismatch", bank=broken)
    broken = dict(archive4); broken.pop("seed244123")
    rejected_arrays("missing_original_archive_seed", archive=broken)
    broken = dict(archive4); broken["seed144123"] = archive4["seed144123"].copy(); broken["seed144123"][0, 1, 0, 0] += 1
    rejected_arrays("archive_ownhistory_broken", archive=broken)
    broken = dict(archive4); broken["seed144123"] = archive4["seed144123"].copy(); broken["seed144123"][0, 0, 33, 0] += 1
    rejected_arrays("original4_firstwindow_changed", archive=broken)
    assert "torch" not in sys.modules and not any(name == "models" or name.startswith("models.") for name in sys.modules)
    assert not (ROOT / contract.OUT_REL / "runtime").exists()
    checks.append({"name": "all_controls_noTorch_noModel_noRuntimeWrites", "passed": True})
    print(json.dumps({"schema": "e171_batch4_contract_cpu_checks_v1", "status": "PASS", "passed": len(checks),
                      "checks": checks, "cpu_seconds": time.monotonic() - started,
                      "expected_original4_firstwindow_raw_sha256": contract.EXPECTED_RAW_SHA,
                      "execution_ready": False, "torch_imported": False}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
