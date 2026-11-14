"""Compare principal-v4 outputs with saved five-epoch controls on matching frames."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import analyze_full_validation_transitions as metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/root_motion_validation/principal_v4"
OLD_STATS = ROOT / "bvh_output/root_motion_validation/sync_v2_metadata/train/bvh_rot"
OLD_GT = ROOT / "results/beat_34/test_on_val_GT/beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/fixStart24/ckpt_e4_sequential_overlap24_rootpure_preflight_seq_gt_v1"
OLD_ROOT = ROOT / "results/beat_34/test_on_val/beat_FM_aa_x0_aligned_sync_v2_root_pilot_v1/fixStart24/ckpt_e4_sequential_overlap24_rootpure_preflight_seq_v1"
OLD_LOOKAHEAD = ROOT / "results/beat_34/test_on_val/beat_FM_aa_x0_aligned_sync_v2_lookahead4_pilot_v1/fixStart20/ckpt_e4_sequential_overlap20_lookahead4_e4_pure_seq_20260921"


def paths(require_teacher=True):
    jobs = json.loads((OUT / "download.json").read_text())
    if len(jobs) < (3 if require_teacher else 2):
        raise RuntimeError("Required bounded validation outputs have not finished downloading")
    gt = ROOT / next(j["root"] for j in jobs if j["gt"])
    pred = ROOT / next(j["root"] for j in jobs if not j["gt"] and j["protocol"] == "sequential")
    teacher_relative = next((j["root"] for j in jobs if j["protocol"] == "teacher_forced"), None)
    teacher = ROOT / teacher_relative if teacher_relative else None
    return gt, pred, teacher, OUT / "metadata/train/bvh_rot"


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / "assets" / script), *map(str,args)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pure-only", action="store_true")
    args = parser.parse_args()
    gt, pred, teacher, stats = paths(require_teacher=not args.pure_only)
    hashes = {}
    for name in ("bvh_mean.npy", "bvh_std.npy"):
        new = hashlib.sha256((stats / name).read_bytes()).hexdigest()
        old = hashlib.sha256((OLD_STATS / name).read_bytes()).hexdigest()
        if new != old:
            raise RuntimeError("Euler export statistics differ; per-candidate conversion required")
        hashes[name] = new
    # Rotation training statistics changed, but the exported Euler normalization
    # must match exactly before the existing common-support comparator is used.
    a, names = metrics.load_windows(gt / "gesture")
    b, old_names = metrics.load_windows(OLD_GT / "gesture")
    if names != old_names or a.shape != b.shape:
        raise RuntimeError("Old/new ground truth windows differ")
    from sync_v1_bvh_export import rotation_error_degrees
    mean, std = np.load(stats / "bvh_mean.npy"), np.load(stats / "bvh_std.npy")
    error = rotation_error_degrees((a*std+mean).reshape(-1,141), (b*std+mean).reshape(-1,141))
    if error["max"] >= 0.001:
        raise RuntimeError(f"GT rotation mismatch: {error}")
    face, fn = metrics.load_windows(gt / "expression")
    old_face, ofn = metrics.load_windows(OLD_GT / "expression")
    if fn != ofn or not np.allclose(face,old_face,rtol=0,atol=1e-6):
        raise RuntimeError("Old/new expression ground truth mismatch")
    chains = metrics.chain_slices(gt, OLD_GT, 100)
    if chains != [(i,i+20) for i in range(0,100,20)]:
        raise RuntimeError(f"Unexpected chains: {chains}")
    (OUT / "comparison_contract.json").write_text(json.dumps({
        "stats_sha256": hashes, "ground_truth_rotation_error_deg": error,
        "ground_truth_expression_max_diff": float(np.max(np.abs(face-old_face))),
        "audio_equal": True, "chains": chains,
        "limitations": "Single seed; multiple training logic fixes, not a single-variable ablation; coefficient metrics are not perceptual face quality."
    }, indent=2), encoding="utf-8")
    run("analyze_full_validation_transitions.py", "--prediction-root", pred,
        "--ground-truth-root", gt, "--stats-root", stats, "--blend", 0,
        "--scope", "preflight", "--prefix-frames", 20, "--commit-frames", 10,
        "--lookahead-frames", 4, "--gesture-layout", "canonical", "--summary-only",
        "--output", OUT / "pure_report.json")
    run("compare_lookahead_common_support.py", "--ground-truth-root", gt,
        "--stats-root", stats, "--candidate", "old_root_e4", 24, 0, OLD_ROOT,
        "--candidate", "old_lookahead_e4", 20, 4, OLD_LOOKAHEAD,
        "--candidate", "principal_v4_e4", 20, 4, pred,
        "--output", OUT / "common_support.json")
    if args.pure_only:
        return
    if "teacher_paired" not in teacher.name:
        raise RuntimeError("Use the RNG-neutral paired teacher diagnostic, not the initial unpaired run")
    pure_gesture,_ = metrics.load_windows(pred / "gesture")
    teacher_gesture,_ = metrics.load_windows(teacher / "gesture")
    pure_face,_ = metrics.load_windows(pred / "expression")
    teacher_face,_ = metrics.load_windows(teacher / "expression")
    starts = [start for start,_ in chains]
    first_window = {"gesture_max_abs_diff":float(np.max(np.abs(pure_gesture[starts]-teacher_gesture[starts]))),
                    "expression_max_abs_diff":float(np.max(np.abs(pure_face[starts]-teacher_face[starts])))}
    if max(first_window.values()) > 1e-6:
        raise RuntimeError(f"Unconditional chain starts do not match RNG-paired control: {first_window}")
    (OUT / "paired_rng_check.json").write_text(json.dumps(first_window,indent=2),encoding="utf-8")
    run("analyze_prefix_exposure_bias.py", "--predicted-prefix-root", pred,
        "--teacher-forced-root", teacher, "--ground-truth-root", gt, "--stats-root", stats,
        "--prefix-frames", 20, "--lookahead-frames", 4,
        "--output", OUT / "prefix_exposure.json")
    groups = {"all": list(range(51)),
              "mouth_jaw": [i for i,n in enumerate(metrics.FACE_COEFFICIENTS) if n.startswith(("mouth","jaw"))],
              "upper_face": [i for i,n in enumerate(metrics.FACE_COEFFICIENTS) if not n.startswith(("mouth","jaw"))]}
    facial = {"scope":"100 windows, only committed frames 20:30; no copied known prefix counted",
              "limitations":"Coefficient fidelity only, not audio-lip synchronization or perceived facial realism",
              "candidates":{}}
    for label,path in (("old_lookahead_e4",OLD_LOOKAHEAD),("principal_v4_e4",pred),("v4_gt_prefix_diagnostic",teacher)):
        values,value_names = metrics.load_windows(path / "expression")
        if value_names != fn or values.shape != face.shape:
            raise RuntimeError("Facial comparison shape mismatch")
        delta = values[:,20:30] - face[:,20:30]
        facial["candidates"][label] = {
            "mse":{group:float(np.mean(delta[:,:,indices]**2)) for group,indices in groups.items()},
            "per_chain_window_mse":np.mean(delta.reshape(5,20,10,51)**2,axis=(0,2,3)).tolist(),
            "significant_out_of_range_rate":float(np.mean((values[:,20:30] < -.01) | (values[:,20:30] > 1.01)))}
    (OUT / "expression_committed.json").write_text(json.dumps(facial,indent=2),encoding="utf-8")
    print(json.dumps(facial,indent=2))


if __name__ == "__main__":
    main()
