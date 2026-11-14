"""CPU-only AST-extracted production temporal loss vs E-073 mirror parity."""

import ast
import hashlib
import json
import math
import sys
import time
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

print("stage: stdlib loaded", flush=True)
import torch
import torch.nn.functional as F
print("stage: torch loaded", flush=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# The datasets package initializer imports the full Beat data stack.  These
# parity methods need only two pure submodules, so give importlib their path.
light_datasets = types.ModuleType("datasets")
light_datasets.__path__ = [str(ROOT / "datasets")]
sys.modules["datasets"] = light_datasets
from datasets import rotation_converter as rot_cvt
from utils.prefix_conditioning import (
    anchor_known_prefix, future_derivative_mask, known_frame_mask,
    prediction_frame_mask,
)
from utils.temporal_training import (
    ARM_CHAIN_NAMES, expression_temporal_errors, gesture_joint_names,
    temporal_frame_weights, temporal_joint_weights, topk_temporal_tail_loss,
    weighted_vector_mse,
)
from utils.training_safety import weighted_prediction_mse
print("stage: lightweight project dependencies loaded", flush=True)


TRAINER = ROOT / "trainers/ddpm_beat_trainer.py"
MIRROR = ROOT / "assets/audit_v5_lowband_against_formal_temporal.py"
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/formal_temporal_mirror_parity_v2.json"
METHODS = (
    "backward_G", "_gesture_rotation_matrices", "_gesture_angular_kinematics",
    "_mean_feature_loss", "_masked_batch_mean", "_weighted_gesture_temporal_loss",
    "_joint_expression_temporal_loss", "_reduce_temporal_loss",
)
TERMS = (
    "loss_vel_rec", "loss_temporal_tail", "loss_acc_rec", "loss_jerk_rec",
    "loss_expression_vel", "loss_expression_acc", "loss_expression_jerk",
)
SEEDS = (1207, 3059)
TIMES = (0.02, 0.22, 0.80)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_functions():
    trainer_ast = ast.parse(TRAINER.read_text(encoding="utf-8"), filename=str(TRAINER))
    classes = [node for node in trainer_ast.body if isinstance(node, ast.ClassDef)
               and node.name == "DDPMTrainer_beat"]
    assert len(classes) == 1
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef)
               and node.name in METHODS]
    assert len(methods) == len(METHODS) and {node.name for node in methods} == set(METHODS)
    extracted_class = ast.ClassDef(name="ExtractedDDPMTrainer", bases=[], keywords=[],
                                   body=methods, decorator_list=[])
    mirror_ast = ast.parse(MIRROR.read_text(encoding="utf-8"), filename=str(MIRROR))
    constants = [node for node in mirror_ast.body
                 if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "EXPRESSION_TERMS"
                         for target in node.targets)]
    assert len(constants) == 1
    functions = [node for node in mirror_ast.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("masked_batch_mean", "formal_temporal_terms")]
    assert len(functions) == 2
    module = ast.fix_missing_locations(ast.Module(body=[extracted_class, *constants, *functions],
                                                  type_ignores=[]))
    namespace = {
        "__builtins__": __builtins__, "torch": torch, "F": F,
        "math": math, "OrderedDict": OrderedDict, "rot_cvt": rot_cvt,
        "anchor_known_prefix": anchor_known_prefix,
        "future_derivative_mask": future_derivative_mask,
        "known_frame_mask": known_frame_mask,
        "prediction_frame_mask": prediction_frame_mask,
        "ARM_CHAIN_NAMES": ARM_CHAIN_NAMES,
        "expression_temporal_errors": expression_temporal_errors,
        "gesture_joint_names": gesture_joint_names,
        "temporal_frame_weights": temporal_frame_weights,
        "temporal_joint_weights": temporal_joint_weights,
        "topk_temporal_tail_loss": topk_temporal_tail_loss,
        "weighted_vector_mse": weighted_vector_mse,
        "weighted_prediction_mse": weighted_prediction_mse,
    }
    exec(compile(module, str(TRAINER), "exec"), namespace)
    return namespace["ExtractedDDPMTrainer"], namespace["formal_temporal_terms"], namespace["masked_batch_mean"]


def options():
    return SimpleNamespace(
        expression_only=False, gesCondition_expression_only=False,
        split_pos=141, expr_weight=1.0, flow_matching=True,
        fm_prefix_condition=True, fm_prefix_loss_free_only=True,
        add_vel_loss=True, vel_loss_start=0,
        vel_loss_weight=1000.0, acc_loss_weight=500.0, jerk_loss_weight=100.0,
        x0_rec_weight=100.0, temporal_tail_loss_weight=250.0,
        temporal_tail_fraction=0.1,
        fm_joint_expression_temporal=True,
        expression_vel_loss_weight=1000.0,
        expression_acc_loss_weight=500.0,
        expression_jerk_loss_weight=100.0,
        temporal_arm_weight=2.0, temporal_forearm_weight=1.5,
        temporal_free_tail_frames=4, temporal_free_tail_weight=3.0,
        temporal_boundary_prefix_frames=20, temporal_boundary_radius=2,
        temporal_boundary_weight=2.0,
        beat_cache_name="beat_4english_15_141_sync_v3_principal_v4",
        dataset_name="beat", sem_rep=None, rot_6d=False,
        diversity_loss_weight=0.0,
    )


def main():
    print("stage: begin AST parity", flush=True)
    if OUT.exists():
        raise FileExistsError(f"Preserve existing evidence: {OUT}")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    trainer_class, mirror_function, masked_mean = extract_functions()
    print("stage: source methods extracted", flush=True)
    opt = options()
    mean = torch.linspace(-0.05, 0.05, 141)
    std = torch.linspace(0.08, 0.4, 141)
    face_std = torch.linspace(0.02, 0.25, 51)
    report = {
        "status": "RUNNING", "trainer_source_sha256": digest(TRAINER),
        "mirror_source_sha256": digest(MIRROR),
        "extracted_method_names": METHODS, "seeds": SEEDS, "times": TIMES,
        "rtol": 1e-5, "atol": 1e-6,
        "model_loaded": False, "checkpoint_loaded": False,
        "dataset_rows_read": 0, "optimizer_step_called": False,
        "cases": [], "wall_time_gate_seconds": 120.0,
    }
    try:
        for seed in SEEDS:
            torch.manual_seed(seed)
            x0 = 0.2 * torch.randn(4, 34, 192)
            mask = torch.zeros((4, 34, 192), dtype=torch.bool)
            mask[:, :20] = True
            known = x0 + 0.02 * torch.randn_like(x0)
            condition = {"gt": known, "outpainting_mask": mask}
            real_x0 = torch.where(mask, known.detach(), x0)
            x1 = torch.randn_like(real_x0)
            target_v = x1 - real_x0
            base_predicted_v = target_v + 0.15 * torch.randn_like(target_v)
            for t in TIMES:
                print(f"stage: start seed={seed} t={t}", flush=True)
                if time.perf_counter() - started > 120:
                    raise TimeoutError("CPU parity wall-time gate exceeded")
                xt = (1 - t) * real_x0 + t * x1
                predicted_x0 = (xt - t * base_predicted_v).detach()
                left = predicted_x0.clone().requires_grad_()
                right = predicted_x0.clone().requires_grad_()
                trainer = trainer_class()
                trainer.opt, trainer.epoch = opt, 4
                trainer.fake_noise, trainer.real_noise = base_predicted_v, target_v
                trainer.real_x0, trainer.fake_x0 = real_x0, left
                trainer.src_mask = torch.ones((4, 34))
                trainer.fm_prefix_condition = condition
                trainer.axis_angle_mean, trainer.axis_angle_std = mean, std
                trainer.face_std = face_std
                trainer.mse_criterion = torch.nn.MSELoss(reduction="none")
                trainer.backward_G()
                mirror = mirror_function(opt, real_x0, right, condition,
                                         mean, std, face_std)
                assert set(mirror) == set(TERMS)
                mirror_main = 1000.0 * masked_mean(
                    weighted_prediction_mse(base_predicted_v, target_v, 141, 1.0, False),
                    torch.cat((torch.zeros(4, 20), torch.ones(4, 14)), dim=1))
                torch.testing.assert_close(trainer.loss_model_pred, mirror_main,
                                           rtol=1e-5, atol=1e-6)
                case = {"seed": seed, "t": t,
                        "main_absolute_difference": float((trainer.loss_model_pred - mirror_main).abs()),
                        "terms": {}}
                for name in TERMS:
                    actual, expected = trainer.loss_terms[name], mirror[name]
                    assert bool(torch.isfinite(actual)) and bool(torch.isfinite(expected))
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    left_gradient = torch.autograd.grad(actual, left, retain_graph=True)[0]
                    right_gradient = torch.autograd.grad(expected, right, retain_graph=True)[0]
                    assert bool(torch.isfinite(left_gradient).all())
                    assert bool(torch.isfinite(right_gradient).all())
                    torch.testing.assert_close(left_gradient, right_gradient,
                                               rtol=1e-5, atol=1e-6)
                    assert not left_gradient[:, :20].any() and left_gradient[:, 20:].any()
                    case["terms"][name] = {
                        "value_absolute_difference": float((actual - expected).abs()),
                        "gradient_max_absolute_difference": float(
                            (left_gradient - right_gradient).abs().max()),
                    }
                report["cases"].append(case)
                print(f"completed seed={seed} t={t}", flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["wall_seconds"] = time.perf_counter() - started
    report["completed_six_cases"] = len(report["cases"]) == 6
    report["status"] = ("MATCHED_SYNTHETIC_TEMPORAL_FORMULA_ONLY"
                        if "error" not in report and report["completed_six_cases"]
                        and report["wall_seconds"] <= 120
                        else "STOP_TEMPORAL_MIRROR_PARITY")
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": report["status"],
                      "completed_cases": len(report["cases"]),
                      "wall_seconds": report["wall_seconds"],
                      "error": report.get("error")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
