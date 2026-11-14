"""CPU-only HuBERT lattice and existing E149 overlap audit; no model inference.

This inspects only the two already-open E149 input clips. It does not rebuild
caches, alter normalization, sample a generator or attribute motion errors.
"""
from __future__ import annotations

import ast
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bvh_output/official_diffsheg/shared_speaker_replication_v1"
OUT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/foundation_audit_v1/audio_timebase.json"
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--facebook--hubert-large-ls960-ft"
            / "snapshots/ece5fabbf034c1073acae96d5401b25be96709d8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_resampler():
    """Execute the actual dataset interpolation expression, without imports."""
    tree = ast.parse((ROOT / "datasets/beat.py").read_text(encoding="utf-8"))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BeatDataset")
    method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "__getitem__")
    nodes = [n for n in ast.walk(method) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "aud_feat" for t in n.targets)
             and "F.interpolate" in ast.unparse(n.value)]
    assert len(nodes) == 1
    expression = nodes[0].value
    code = compile(ast.Expression(body=expression), "dataset_interpolation_expression", "eval")

    def apply(values, target_length):
        # The original expression ends in squeeze(), so use two feature columns
        # for scalar tests and preserve the dataset's [time, feature] contract.
        return eval(code, {"F": F, "aud_feat": values,
                           "tar_pose": torch.empty(target_length, 1)})

    return apply, {"file": "datasets/beat.py", "line": nodes[0].lineno,
                   "expression": ast.unparse(expression)}


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true",
                        help="Recompute and compare with the saved report without writing it")
    parser.add_argument("--replace-own-report", action="store_true",
                        help="Explicitly regenerate this audit's report after editing its script")
    args = parser.parse_args()
    if args.verify_existing and args.replace_own_report:
        raise ValueError("Choose verification or regeneration")
    if OUT.exists() and not (args.verify_existing or args.replace_own_report):
        raise RuntimeError(f"Refusing to overwrite an existing audit: {OUT}")
    torch.set_num_threads(1)
    protocol = read(SOURCE / "protocol.json")
    assert digest(SOURCE / "inputs.npz") == protocol["input_sha256"]
    expected_clips = ["2_scott_0_26_26", "4_lawrence_0_108_108"]
    assert [s["clip"] for s in protocol["sources"]] == expected_clips
    with np.load(SOURCE / "inputs.npz", allow_pickle=False) as bank:
        audio = bank["audio"].astype(np.float64)
        hubert = bank["hubert"].astype(np.float64)
    assert audio.shape == (2, 16, 36266)
    assert hubert.shape == (2, 16, 34, 1024)
    assert np.isfinite(audio).all() and np.isfinite(hubert).all()
    cfg = read(SNAPSHOT / "config.json")
    processor = read(SNAPSHOT / "preprocessor_config.json")
    assert processor["sampling_rate"] == 16000
    length, jump, field = audio.shape[-1], 1, 1
    for kernel, stride in zip(cfg["conv_kernel"], cfg["conv_stride"]):
        length = (length - kernel) // stride + 1
        field += (kernel - 1) * jump
        jump *= stride
    centers = ((field - 1) / 2 + np.arange(length) * jump) / 16000
    resample, expression = source_resampler()
    values = torch.tensor(np.stack([centers, centers], axis=-1), dtype=torch.float64)
    current = resample(values, 34).numpy()[:, 0]
    expected = centers[0] + (centers[-1] - centers[0]) * np.arange(34) / 33
    assert np.allclose(current, expected, rtol=0, atol=1e-14)
    pose_times = np.arange(34) / 15
    error_ms = (current - pose_times) * 1000
    nominal_overlap_ms = (current[10:] - (current[:24] + 10 / 15)) * 1000
    assert np.allclose(nominal_overlap_ms, np.full(24, 1000 * (2.24 / 33 - 1 / 15) * 10), atol=1e-11)

    # An affine feature carrying absolute time isolates coordinate resampling:
    # no contextual model, waveform normalization or learned delay is involved.
    # Physical-time interpolation fixes interior lattice alignment only. Frame
    # zero lacks past context and is deliberately reported rather than hidden.
    timestamp_examples = []
    for start_frame in [100, 110]:
        audio_origin = int(np.floor(start_frame * 16000 / 15)) / 16000
        sample_times = audio_origin + centers
        query = start_frame / 15 + pose_times
        mapped = np.interp(query, sample_times, sample_times)
        interior = (query >= sample_times[0]) & (query <= sample_times[-1])
        assert np.max(np.abs(mapped[interior] - query[interior])) < 1e-14
        timestamp_examples.append({"start_frame": start_frame, "audio_origin": audio_origin,
                                   "query_times": query.tolist(), "mapped_times": mapped.tolist(),
                                   "interior_mask": interior.tolist(),
                                   "first_frame_edge_clamp_error_ms": float((mapped[0] - query[0]) * 1000)})
    corrected_a = np.asarray(timestamp_examples[0]["mapped_times"])[10:]
    corrected_b = np.asarray(timestamp_examples[1]["mapped_times"])[:24]
    mask = np.asarray(timestamp_examples[0]["interior_mask"])[10:] & np.asarray(timestamp_examples[1]["interior_mask"])[:24]
    fixed_overlap_error = float(np.max(np.abs(corrected_a[mask] - corrected_b[mask])))
    assert mask.sum() == 23 and fixed_overlap_error < 1e-14

    empirical = []
    element_count = 0
    for c, source in enumerate(protocol["sources"]):
        pairs = []
        deltas = []
        for w in range(15):
            frame = source["source_start_frame15"] + 10 * w
            a_origin = int(np.floor(frame * 16000 / 15))
            b_origin = int(np.floor((frame + 10) * 16000 / 15))
            shift = b_origin - a_origin
            raw_a, raw_b = audio[c, w, shift:], audio[c, w + 1, :-shift]
            assert np.array_equal(raw_a, raw_b)
            a, b = hubert[c, w, 10:], hubert[c, w + 1, :24]
            delta = a - b
            element_count += delta.size
            denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
            cosine = np.sum(a * b, axis=-1) / np.maximum(denom, np.finfo(float).tiny)
            pair = {"earlier_window_index": source["window_indices"][w],
                    "later_window_index": source["window_indices"][w + 1],
                    "overlap_source_frames15_half_open": [frame + 10, frame + 34],
                    "frames": 24, "features": 1024,
                    "raw_wave_overlap_exact": True,
                    "feature_difference_rms": rms(delta),
                    "feature_difference_max_abs": float(np.max(np.abs(delta))),
                    "relative_rms_to_pair_energy": rms(delta) / np.sqrt((rms(a) ** 2 + rms(b) ** 2) / 2),
                    "mean_frame_cosine_similarity": float(cosine.mean()),
                    "wave_window_mean_earlier": float(audio[c, w].mean()),
                    "wave_window_mean_later": float(audio[c, w + 1].mean()),
                    "wave_window_std_earlier": float(audio[c, w].std()),
                    "wave_window_std_later": float(audio[c, w + 1].std())}
            pairs.append(pair)
            deltas.append(delta)
        empirical.append({"clip": source["clip"], "all_15_pairs": pairs,
                          "pooled_overlap_difference_rms": rms(np.stack(deltas)),
                          "pair_relative_rms_min_max": [min(p["relative_rms_to_pair_energy"] for p in pairs), max(p["relative_rms_to_pair_energy"] for p in pairs)],
                          "pair_mean_cosine_min_max": [min(p["mean_frame_cosine_similarity"] for p in pairs), max(p["mean_frame_cosine_similarity"] for p in pairs)]})

    source_files = [ROOT / p for p in ["datasets/beat.py", "build_hubert_cache.py", "utils/hubert.py", "utils/cache_versions.py", "trainers/ddpm_beat_trainer.py"]]
    source_bindings = {}
    for path in source_files:
        key = path.relative_to(ROOT).as_posix()
        actual = digest(path)
        prior = protocol["production_source_hashes"].get(key)
        if prior is not None:
            assert actual == prior, f"Changed E149 source: {key}"
        source_bindings[key] = {"sha256": actual, "matches_e149_if_bound": actual == prior if prior else None}
    checkpoint_configs = {}
    for name in ["beat_FM_aa_principal_v5_full_lr_control_v1", "beat_FM_aa_principal_v5_hand_field_preservation_gesture_only_remote_v1"]:
        path = ROOT / "checkpoints/beat" / name / "local_config.json"
        config = read(path)
        keys = ["beat_cache_name", "addHubert", "encode_hubert", "use_aud_feat", "n_poses", "stride", "pose_fps", "audio_norm", "facial_norm", "axis_angle", "rot_6d"]
        checkpoint_configs[name] = {"sha256": digest(path), "effective_fields": {k: config.get(k) for k in keys}}
    prior_path = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/multiwindow_model_condition_overlap_v2.json"
    prior = read(prior_path)
    result = {
        "status": "PASS_TIMEBASE_CONTRACT_GAP_CONFIRMED_NOT_MOTION_CAUSALITY",
        "scope": "CPU-only source-expression/synthetic audit and existing E149 input overlap; zero model calls, no new clips, no training, no cache mutation.",
        "input_sha256": digest(SOURCE / "inputs.npz"), "e149_protocol_sha256": digest(SOURCE / "protocol.json"),
        "source_bindings": source_bindings, "auditor_sha256": digest(__file__),
        "hubert_snapshot": str(SNAPSHOT),
        "hubert_config_sha256": digest(SNAPSHOT / "config.json"),
        "hubert_processor_sha256": digest(SNAPSHOT / "preprocessor_config.json"),
        "checkpoint_configs": checkpoint_configs, "dataset_expression": expression,
        "convolution_lattice": {"conv_kernel": cfg["conv_kernel"], "conv_stride": cfg["conv_stride"],
                                "wave_samples": audio.shape[-1], "token_count": length,
                                "stride_samples": jump, "receptive_field_samples": field,
                                "center_convention": "Midpoint of convolution receptive-field sample indices; not a measured semantic/phonetic latency.",
                                "first_center_seconds": float(centers[0]), "last_center_seconds": float(centers[-1])},
        "synthetic_affine_timestamp": {"current_first_last_error_ms": error_ms[[0, -1]].tolist(),
                                       "current_all_frame_error_ms": error_ms.tolist(),
                                       "current_same_physical_overlap_mismatch_ms": nominal_overlap_ms.tolist(),
                                       "timestamp_interpolation_interior_overlap_frames": int(mask.sum()),
                                       "timestamp_interpolation_interior_max_overlap_error_seconds": fixed_overlap_error,
                                       "timestamp_examples": timestamp_examples},
        "existing_input_overlap": empirical, "overlap_elements_described": element_count,
        "prior_known_evidence": {
            "path": prior_path.relative_to(ROOT).as_posix(), "sha256": digest(prior_path),
            "status": prior["status"], "adjacency_count": prior["adjacency_count"],
            "record": "paper-workbench/records/2026-09-25-v5-crosswindow-conditioning-consistency.md",
            "what_is_new_here": "Overlap inequality was already known. This audit isolates endpoint coordinate warping with a synthetic time signal and traces the training-versus-custom-audio front-end contract."},
        "training_vs_custom_audio": {
            "training": {"wave_crop": "datasets/beat.py:728-735; 34 frames / 36266 samples per item",
                         "mel": "datasets/beat.py:763-769; resample and centered mel separately per crop",
                         "hubert": "build_hubert_cache.py:94-112; processor normalizes and model encodes each crop independently; dataset then endpoint-resizes to 34 frames at datasets/beat.py:894"},
            "custom_audio": {"sample_rate": "trainers/ddpm_beat_trainer.py:2078-2083 explicitly loads 16 kHz, so the historical 22.05 kHz loader issue is already fixed here",
                             "mel": "trainers/ddpm_beat_trainer.py:2088-2116; full-audio resample/mel before motion-window slicing",
                             "hubert_normalization": "trainers/ddpm_beat_trainer.py:2341; processor called on the whole audio before chunking",
                             "hubert_context": "trainers/ddpm_beat_trainer.py:2356-2377; approximately 20-second contextual chunks, versus training's 2.267-second crops",
                             "hubert_resize_slice": "trainers/ddpm_beat_trainer.py:2123-2135; concatenate long-audio features, endpoint-resize to full motion duration, then slice 34-frame windows",
                             "style_ids": "trainers/ddpm_beat_trainer.py:2030 uses IDs2/4/6/8; E9/E140 speaker eligibility must be checked separately before deployment"},
            "conclusion": "The shared 16 kHz rate does not make conditioning equivalent. Normalization support, bidirectional context, interpolation extent and mel edge padding differ between training and this deployment entry point.",
            "e149_scope": "E149 compares fixed already-interpolated cache inputs at equal starts. This custom-audio front-end mismatch is outside E149 and cannot explain its within-cache quality results.",
            "not_tested": "No actual full-audio HuBERT inference, no causal attribution, and no generated-motion quality comparison in this CPU audit."},
        "separated_sources": {
            "coordinate_mapping": "Confirmed independently by affine absolute-time features: endpoint resizing does not respect the convolution lattice or pose physical time.",
            "waveform_normalization_and_context": f"Processor do_normalize={processor.get('do_normalize')}; build_hubert_cache encodes each crop separately with bidirectional contextual attention. Both can change overlapping features even after correct timestamps. Their causal shares are not estimated.",
            "other_effects": "Integer waveform crop origins and convolution stride phases also differ; the nominal 12.121 ms synthetic result omits <=1 sample origin rounding. Empirical feature differences include all effects, not just interpolation."},
        "repair_scope": "First prototype explicit audio-feature timestamps and fixed-context chunk ownership with boundary/mask rules in a new versioned cache path. Full-clip encoding changes right context and is not equivalent to streaming. Do not replace trained-model inputs silently.",
        "limits": ["No causal estimate for E9/E140 error, hand history drift or the official 160-degree event.",
                   "Overlapping windows are not independent samples; per-pair data are descriptive.",
                   "A corrected synthetic lattice does not make independently contextualized learned features identical.",
                   "No claim that all conditioning features require overlap identity; future-context and latency contracts must be declared first."]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.verify_existing:
        assert read(OUT) == result, "Saved report differs from current source/input recomputation"
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(OUT), "feature_elements": element_count,
                      "first_last_time_error_ms": error_ms[[0, -1]].tolist(),
                      "nominal_overlap_time_mismatch_ms": float(nominal_overlap_ms[0]),
                      "per_clip_rms": [x["pooled_overlap_difference_rms"] for x in empirical]}, indent=2))


if __name__ == "__main__":
    main()
