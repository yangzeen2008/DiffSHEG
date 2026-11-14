"""Bounded E173 CPU admission controls; never decode input/prediction arrays."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assets"))
import e9_six_source_summary_contract_v1 as contract


def rejected(call):
    try:
        call()
    except contract.ContractError:
        return
    raise AssertionError("Invalid admission unexpectedly accepted")


def run():
    checks = []
    # The in-memory structural template intentionally does not pretend that
    # synthetic source triples establish file identity. File validation follows
    # in the real final make/load control after all new source files are present.
    template = {"schema": contract.SCHEMA, "experiment": "E173", "status": contract.STATUS,
                "output_dir": contract.OUT_REL, "inputs": copy.deepcopy(contract.PINNED_INPUTS),
                "historical_source_bindings": copy.deepcopy(contract.HISTORICAL_SOURCE_BINDINGS),
                "source_hashes": {name: {"path": name, "bytes": 1, "sha256": "0"*64} for name in contract.SOURCE_RELS},
                "spec": copy.deepcopy(contract.SPEC), "resource_caps": copy.deepcopy(contract.CAPS),
                "scientific_scope": copy.deepcopy(contract.SCIENCE_SCOPE), "model_calls": 0, "gpu_calls": 0,
                "optimizer_updates": 0, "training_authorized": False, "sealed_holdout_read": False,
                "default_changed": False, "formal_main_table_admitted": False}
    with mock.patch.object(Path, "open", side_effect=AssertionError("Structural check must not open files")):
        contract.validate_protocol(template, verify_files=False)
    assert "torch" not in sys.modules and "numpy" not in sys.modules
    checks.append("CPU structural validation opens no files, imports no Torch/NumPy, grants no execution readiness")

    def mutate_protocol(label, change):
        value = copy.deepcopy(template)
        change(value)
        rejected(lambda: contract.validate_protocol(value, verify_files=False))
        checks.append(label)

    mutate_protocol("Fixed report SHA cannot be replaced by status-only fake evidence",
                    lambda p: p["inputs"]["e169_report"].update(sha256="0"*64))
    mutate_protocol("Missing input audit tag rejects", lambda p: p["inputs"].pop("e169_audit"))
    mutate_protocol("Extra input tag rejects", lambda p: p["inputs"].update(extra=copy.deepcopy(p["inputs"]["e172_report"])))
    mutate_protocol("Six-source order cannot swap old batch2 and originalbatch4 positions",
                    lambda p: p["spec"]["clips"].reverse())
    mutate_protocol("Six clips cannot be relabeled six speakers", lambda p: p["spec"].update(speaker_count=6))
    mutate_protocol("Nested seed identities cannot be reordered", lambda p: p["spec"]["seeds"].reverse())
    mutate_protocol("GPU readiness field is outside the CPU contract", lambda p: p.update(execution_ready=True))
    mutate_protocol("Model-call counter rejects bool masquerading as integer zero", lambda p: p.update(model_calls=False))
    mutate_protocol("Training promotion rejects", lambda p: p.update(training_authorized=True))
    mutate_protocol("Expanded CPU resource budget rejects", lambda p: p["resource_caps"].update(wall_seconds=61))
    mutate_protocol("Population admission rejects", lambda p: p["scientific_scope"].update(population_generalization=True))
    invalid = copy.deepcopy(template)
    invalid["inputs"]["e172_report"]["sha256"] = "0"*64
    with mock.patch.object(contract, "read_json", side_effect=AssertionError("Invalid protocol cannot reach report load")):
        rejected(lambda: contract.load_reports(invalid))
    checks.append("Producer report loader cannot bypass fixed-input admission or read invalid report evidence")

    items = {tag: contract.read_json(ROOT / value["path"]) for tag, value in contract.PINNED_INPUTS.items()}
    contract.validate_evidence(items)
    checks.append("Current seventeen pinned JSONs have complete actual audit/report/input/GT joins")

    def mutate_evidence(tag, label, change):
        value = dict(items)
        value[tag] = copy.deepcopy(items[tag])
        change(value[tag])
        rejected(lambda: contract.validate_evidence(value))
        checks.append(label)

    mutate_evidence("e169_audit", "E169 independent audit PASS status is required beyond hash metadata",
                    lambda p: p.update(status="PARTIAL"))
    mutate_evidence("e169_final", "E169 final report binding must cover this exact report digest",
                    lambda p: p["quality_metrics"].update(sha256="0"*64))
    mutate_evidence("e172_graph", "E172 actual report must be included in graph independent SHA coverage",
                    lambda p: p.update(verified_bindings=[v for v in p["verified_bindings"] if v != contract.PINNED_INPUTS["e172_report"]]))
    mutate_evidence("e172_math", "E172 math cannot have a PASS status without exact report SHA coverage",
                    lambda p: p.update(verified_bindings=[v for v in p["verified_bindings"] if v != contract.PINNED_INPUTS["e172_report"]]))
    mutate_evidence("e172_ready", "Cross-job checkpoint metadata mismatch rejects",
                    lambda p: p["backend_identity_protocol"]["inputs"]["checkpoint"].update(sha256="0"*64))
    mutate_evidence("expanded_data_card", "GT184 physical input support cannot silently change",
                    lambda p: p["array_schema"]["raw_gt_axis_angle"]["shape"].__setitem__(1, 180))
    mutate_evidence("e169_report", "Duplicate source/seed base panel rejects despite unchanged panel inventory count",
                    lambda p: p["quality"]["condition_panels"][1].update(clip=p["quality"]["condition_panels"][0]["clip"],
                        seed=p["quality"]["condition_panels"][0]["seed"]))
    mutate_evidence("compatibility_review", "Compatibility issues cannot be hidden by PASS status",
                    lambda p: p.update(issues=["unresolved identity mismatch"]))

    with tempfile.TemporaryDirectory(prefix="e173_contract_json_") as folder:
        path = Path(folder) / "bad.json"
        path.write_text('{"value":1,"value":2}', encoding="utf-8")
        rejected(lambda: contract.read_json(path))
        path.write_text('{"value":NaN}', encoding="utf-8")
        rejected(lambda: contract.read_json(path))
    checks.append("Duplicate keys and nonfinite JSON constants reject")
    rejected(lambda: contract.safe_path("../outside.json"))
    checks.append("Escaping identity paths reject")

    # Current-source fixture gate after peer files exist; this checks the actual
    # JSON-only API without producing a protocol or report on disk.
    protocol = contract.make_protocol()
    loaded = contract.load_reports(protocol)
    assert set(loaded) == {"E169", "E172"}
    assert [loaded[tag]["schema"] for tag in loaded] == [contract.REPORT_SCHEMAS[tag] for tag in loaded]
    assert "torch" not in sys.modules and "numpy" not in sys.modules
    checks.append("Actual make/validate/load APIs pass pinned file identity with no production publication or framework import")
    return checks


if __name__ == "__main__":
    checks = run()
    print(json.dumps({"status": "PASS_CPU_JSON_SUMMARY_CONTRACT_CONTROLS", "checks": len(checks),
                      "names": checks, "model_calls": 0, "gpu_calls": 0,
                      "prediction_npz_decoded": False, "input_npz_decoded": False,
                      "torch_imported": "torch" in sys.modules, "numpy_imported": "numpy" in sys.modules},
                     ensure_ascii=False))
