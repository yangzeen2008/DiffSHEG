"""CPU-only no-prefix training/sampling contract check for archived E095 code."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from models.flow_matching import FlowMatching
from utils.prefix_conditioning import (
    future_derivative_mask,
    make_training_prefix_condition,
    normalize_prefix_condition,
    prediction_frame_mask,
)


BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
PROTOCOL = BASE / "late_lr_pair_v1/protocol.json"
OUT = BASE / "no_prefix_contract_v1/summary.json"
SOURCES = (
    "utils/prefix_conditioning.py", "models/flow_matching.py",
    "models/transformer.py", "trainers/ddpm_beat_trainer.py",
    "assets/run_v5_late_lr_pair.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ZeroField:
    def __call__(self, x: torch.Tensor, timesteps: torch.Tensor, **kwargs) -> torch.Tensor:
        condition = normalize_prefix_condition(x, kwargs.get("y"))
        assert not condition["gt"].any()
        assert not condition["outpainting_mask"].any()
        return torch.zeros_like(x)


def main() -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    source_hashes = {name: sha(ROOT / name) for name in SOURCES}
    assert all(source_hashes[name] == protocol["source_hashes"][name] for name in SOURCES)
    # Synthetic data only; unconditional training rows may retain hidden GT
    # values in the dict, but the model-visible context is zero after masking.
    torch.manual_seed(136)
    motion = torch.randn(3, 34, 192)
    train = make_training_prefix_condition(
        motion, prefix_frames=20,
        unconditional_probability=1.0, context_noise_std=.02)
    empty = {"gt": torch.zeros_like(motion),
             "outpainting_mask": torch.zeros_like(motion, dtype=torch.bool)}
    assert torch.equal(train["outpainting_mask"], empty["outpainting_mask"])
    visible_train = torch.where(train["outpainting_mask"], train["gt"],
                                torch.zeros_like(motion))
    assert torch.equal(visible_train, empty["gt"])
    valid = torch.ones(3, 34)
    assert torch.equal(prediction_frame_mask(valid, train, free_only=True), valid)
    for order in (1, 2, 3):
        assert torch.equal(future_derivative_mask(valid, train, order=order),
                           torch.ones(3, 34 - order))
    flow = FlowMatching(SimpleNamespace(
        fm_prefix_condition=True, fm_sample_steps=4, fm_solver="rk4",
        fm_transition_blend=0, fm_rotation_speed_limit_deg=0.,
        fm_rotation_smoothing_strength=0.))
    with torch.no_grad():
        torch.manual_seed(136)
        normal = flow.sample(ZeroField(), motion.shape, {"y": None},
                             progress=False, device="cpu")
        torch.manual_seed(136)
        masked = flow.sample_with_inpaint(
            ZeroField(), motion.shape, {"y": empty}, empty,
            progress=False, device="cpu")
    assert torch.equal(normal, masked)
    result = {
        "status": "SYNTHETIC_NO_PREFIX_CONTRACT_PASS",
        "E095_protocol_sha256": sha(PROTOCOL), "source_sha256": source_hashes,
        "training_unconditional_mask_all_false": True,
        "training_model_visible_context_matches_inference_zero_context": True,
        "prediction_and_temporal_masks_cover_all_free_frames": True,
        "zero_mask_sample_vs_inpaint_max_abs_diff":
            float(torch.max(torch.abs(normal - masked)).item()),
        "model_checkpoint_calls": 0, "optimizer_updates": 0,
        "sealed_candidates_opened": False,
        "limits": "Synthetic CPU mask and zero-field sampler parity, not a trained-model quality experiment. Confirms the no-prefix interface and source identity only; first-window fidelity, optimization adequacy and closed-loop behavior remain unproved.",
    }
    OUT.parent.mkdir(exist_ok=True)
    if OUT.exists():
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"],
                      "sources_bound": len(source_hashes),
                      "sample_max_diff": result["zero_mask_sample_vs_inpaint_max_abs_diff"]}),
          flush=True)


if __name__ == "__main__":
    main()
