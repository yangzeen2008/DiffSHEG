"""CPU admission/input controls for the original-layout full batch4 schedule."""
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
from assets import e9_batch4_quality_first_contract_v1 as contract


def main():
    started = time.monotonic()
    protocol = contract.make_protocol()
    assert protocol["execution_ready"] is False and protocol["target_preflight"] is None
    assert protocol["ready_context_bindings"] is None
    assert len(protocol["source_hashes"]) == 101 and len(protocol["expanded_source_bindings"]) == 37
    assert len(protocol["first_seed_source_bindings"]) == 4
    assert not (ROOT / contract.OUT_REL / "runtime").exists()
    checks = [{"name": "CPU_default101sources37plus4inputs_unready_no_runtime", "passed": True}]

    def rejected(name, transform, **kwargs):
        changed = copy.deepcopy(protocol)
        transform(changed)
        try:
            contract.validate_protocol(changed, verify_files=False, **kwargs)
        except (ValueError, KeyError) as error:
            checks.append({"name": name, "passed": True, "rejection": str(error)})
            return
        raise AssertionError("Invalid fullchain protocol accepted: " + name)

    rejected("CPU_unready_execution_denied", lambda value: None, require_ready=True)
    rejected("old_coldwindow_schema_denied", lambda value: value.update(schema="e9_batch4_cost_probe_v1"))
    rejected("old_batch2_shape_denied", lambda value: value["spec"].update(shape=[2, 34, 192]))
    rejected("split_originalbatch4_denied", lambda value: value["spec"].update(batch_size=2))
    rejected("sliced6batch_denied", lambda value: value["spec"].update(global_clip_slice=[0, 6]))
    rejected("sourceclip_permutation_denied", lambda value: value["clips"].reverse())
    rejected("only_one_seed_denied", lambda value: value["spec"].update(seeds=[144123]))
    rejected("step25_first_denied", lambda value: value["spec"].update(steps=[25, 50]))
    rejected("warm25_before_full50gate_denied", lambda value: value["spec"].update(schedule="both warmups first"))
    rejected("onewindow_replay_gate_denied", lambda value: value["spec"].update(replay_gate="first_window_only"))
    rejected("teacher_history_denied", lambda value: value["spec"].update(own_generated_history=False))
    rejected("incorrect_history_slice_denied", lambda value: value["spec"].update(next_history=[14, 34]))
    rejected("lookahead_in_commits_denied", lambda value: value["spec"].update(later_commit=[20, 34]))
    rejected("three_repeat_budget_denied", lambda value: value["spec"].update(repetitions=3))
    rejected("cold200_is_not_full9900_denied", lambda value: value["spec"].update(field_calls_expected=200))
    rejected("fieldcap_extension_denied", lambda value: value["resource_caps"].update(field_calls=30000))
    rejected("wallcap_extension_denied", lambda value: value["resource_caps"].update(wall_seconds=901))
    rejected("raw_export_extension_denied", lambda value: value["resource_caps"].update(raw_export_bytes=64 << 20))
    rejected("training_admission_denied", lambda value: value["spec"].update(training_authorized=True))
    rejected("holdout_admission_denied", lambda value: value["spec"].update(sealed_holdout_read=True))
    rejected("default_promotion_denied", lambda value: value["spec"].update(default_promotion_authorized=True))
    rejected("formal_main_table_admission_denied", lambda value: value["spec"].update(formal_main_table_admitted=True))
    rejected("packet_archive_missing_denied", lambda value: value["input_bindings"].pop("expanded_e9_archive"))
    rejected("packet_redirect_denied", lambda value: value["input_bindings"]["expanded_inputs"].update(path="other/bank.npz"))
    rejected("source37_missing_denied", lambda value: value["expanded_source_bindings"].pop(next(iter(value["expanded_source_bindings"]))))
    rejected("first_seed_provenance_missing_denied", lambda value: value["first_seed_source_bindings"].pop(next(iter(value["first_seed_source_bindings"]))))
    rejected("inherited_contract_drift_denied", lambda value: value["inherited_input_contract_binding"].update(sha256="0" * 64))
    rejected("E9_checkpoint_drift_denied", lambda value: value["backend_identity_protocol"]["historical_identity"].update(checkpoint_sha256="0" * 64))
    rejected("inherited_source_drift_denied", lambda value: value["source_hashes"].update({"assets/run_e9_solver_comparison.py": "0" * 64}))
    rejected("frozen_scientific_source_drift_denied", lambda value: value["source_hashes"].update({"assets/analyze_e9_solver_seams_v1.py": "0" * 64}))
    rejected("unbound_source_denied", lambda value: value["source_hashes"].update({"assets/unbound.py": "0" * 64}))
    rejected("fake_CPU_ready_context_denied", lambda value: value.update(ready_context_bindings={}))
    rejected("fake_ready_without_target_denied", lambda value: value.update(execution_ready=True, status="FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"))

    old_backend = contract.read_json(ROOT / contract.inherited.READY_CONTEXT_PATHS["target_protocol"])
    def use_old_target(value):
        value["backend_identity_protocol"] = copy.deepcopy(old_backend)
        value["target_preflight"] = copy.deepcopy(old_backend["target_preflight"])
        value["execution_ready"] = True
        value["status"] = "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"
    rejected("E171_stopproof_cannot_admit_E172", use_old_target)

    fresh_backend = contract.read_json(ROOT / contract.READY_CONTEXT_PATHS["target_protocol"])
    fresh_context = contract._ready_context(fresh_backend, root=ROOT, verify_files=True)
    assert len(fresh_context) == 8
    ready = copy.deepcopy(protocol)
    ready["backend_identity_protocol"] = fresh_backend
    ready["execution_ready"] = True
    ready["status"] = "FROZEN_TARGET_READY_FOR_SINGLE_BOUNDED_RUN"
    ready["target_preflight"] = copy.deepcopy(fresh_backend["target_preflight"])
    ready["ready_context_bindings"] = fresh_context
    contract.validate_protocol(ready, verify_files=False, require_ready=True)
    checks.append({"name": "fresh_actual_E172_zero_model_preflight8_joined_native_stop_proof", "passed": True})

    bank4, archive4 = contract.load_bank(protocol)
    assert bank4["mel"].shape == (4, 16, 34, 128) and bank4["hubert"].shape == (4, 16, 34, 1024)
    assert bank4["raw_gt_axis_angle"].shape == (4, 184, 141) and bank4["raw_gt_face"].shape == (4, 184, 51)
    assert all(contract.raw_sha256(archive4[key]) == digest for key, digest in contract.EXPECTED_ARCHIVE_SHA.items())
    assert sum(array.nbytes for array in archive4.values()) == 3342336
    assert protocol["spec"]["field_calls_quality"] + protocol["spec"]["field_calls_warmups"] == 9900
    assert 2 + 2 * 2 * 16 == protocol["spec"]["completed_windows"] == 66
    checks.append({"name": "actual_sealed6bank_then_bitwise_original4_both_full_archives", "passed": True})

    def rejected_archive(name, transform):
        changed = {key: array.copy() for key, array in archive4.items()}
        transform(changed)
        try:
            contract.validate_archive(changed)
        except ValueError as error:
            checks.append({"name": name, "passed": True, "rejection": str(error)})
            return
        raise AssertionError("Invalid fullchain archived bank accepted: " + name)

    rejected_archive("archive_missing_second_seed", lambda arrays: arrays.pop("seed244123"))
    rejected_archive("archive_extra_seed", lambda arrays: arrays.update(seed344123=arrays["seed144123"]))
    rejected_archive("archive_batch2_split", lambda arrays: arrays.update(seed144123=arrays["seed144123"][:2]))
    rejected_archive("archive_float64_precision", lambda arrays: arrays.update(seed144123=arrays["seed144123"].astype(np.float64)))
    rejected_archive("archive_nonfinite", lambda arrays: arrays["seed144123"].__setitem__((0, 0, 33, 0), np.nan))
    rejected_archive("archive_later_seed_ownhistory_break", lambda arrays: arrays["seed244123"].__setitem__((0, 9, 0, 0), np.float32(1)))
    def one_ulp_tail(arrays):
        a = arrays["seed244123"]
        a[3, 15, 33, 191] = np.nextafter(a[3, 15, 33, 191], np.float32(np.inf))
    rejected_archive("all_window_gate_rejects_late_second_seed_oneULP_tail", one_ulp_tail)
    rejected_archive("archive_original_speaker_order", lambda arrays: arrays.update(seed144123=arrays["seed144123"][[1, 0, 2, 3]].copy()))

    stats = {key: np.load(ROOT / protocol["backend_identity_protocol"]["inputs"][key]["path"], allow_pickle=False)
        for key in ("aa_mean", "aa_std", "face_mean", "face_std")}
    changed = dict(bank4)
    changed["target_joined"] = bank4["target_joined"].copy()
    changed["target_joined"][0, 170, 0] += 1
    try:
        contract.validate_arrays(changed, archive4, stats, batch=4)
    except ValueError as error:
        checks.append({"name": "physical_GT_join_cannot_silently_drift", "passed": True, "rejection": str(error)})
    else:
        raise AssertionError("Mismatched GT join accepted")
    assert "torch" not in sys.modules and not any(name == "models" or name.startswith("models.") for name in sys.modules)
    assert not (ROOT / contract.OUT_REL / "runtime").exists()
    checks.append({"name": "all_controls_noTorch_noModel_no_runtime_publication", "passed": True})
    print(json.dumps({"schema": "e172_batch4_full_contract_cpu_checks_v1", "status": "PASS", "passed": len(checks),
        "checks": checks, "cpu_seconds": time.monotonic() - started,
        "expected_original4_fullarchive_raw_sha256": contract.EXPECTED_ARCHIVE_SHA,
        "expected_calls": 9900, "source_count": 101, "source_hashes": protocol["source_hashes"],
        "inherited_input_contract_binding": contract.INHERITED_BINDING,
        "execution_ready": False, "torch_imported": False},
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
