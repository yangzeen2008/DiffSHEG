"""E149: prospective shared-speaker replication; zero training updates.

Each worker is a separate process so upstream and current model imports cannot
mix. Run two fixed seeds on two other previously opened fit clips.
"""
import argparse
import ast
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "bvh_output/official_diffsheg/shared_speaker_replication_v1"
OLD = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/hand_history_distribution_v1"
SMOKE = ROOT / "bvh_output/official_diffsheg/baseline_v1"
UP = ROOT / "archives/downloads/official_diffsheg"
CFG = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/hand_field_preservation_remote_v1/config.json"
SEEDS = (144123, 244123)
COUNT = 2
PRIOR = ROOT / "bvh_output/official_diffsheg/paired_diagnostic_v1"
FIT = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA/brow_information_split_v1"
sys.path.insert(0, str(ROOT))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for x in iter(lambda: f.read(8 << 20), b""):
            h.update(x)
    return h.hexdigest()


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def join_fm(a):
    return np.concatenate([a[:, 0, :30], a[:, 1:, 20:30].reshape(len(a), 150, 192)], axis=1)


def select_open_sources():
    """Freeze selection and directional tests before reading selected cache rows."""
    from audit_official_diffsheg_speakers import require_shared_speakers
    from reserve_v5_brow_information_split import source_mapping, strings
    audit = read(PRIOR / "speaker_audit.json")
    assert audit["status"] == "PASS" and audit["shared_ids"] == [2, 4]
    assert require_shared_speakers([1, 3], audit) == [2, 4]
    try:
        require_shared_speakers([0, 1, 2, 3], audit)
    except ValueError:
        pass
    else:
        raise AssertionError("Coverage negative control must reject IDs 1/3")
    previous = read(PRIOR / "protocol.json")
    assert audit["evidence"]["official"]["checkpoint_sha256"] == previous["official_checkpoint_sha256"]
    assert audit["evidence"]["e9"]["checkpoint_sha256"] == previous["checkpoint_sha256"]["e9"]
    fit_protocol = read(FIT / "protocol.json")
    fit_run, fit_verify = read(FIT / "fit_run.json"), read(FIT / "fit_verification.json")
    assert fit_verify["status"] == "PASS_FIT_ROLLOUT_INTEGRITY"
    assert fit_run["fit_clips"] == fit_verify["fit_clips"] == 32
    assert sha(FIT / "fit_rollouts.npz") == fit_run["fit_rollouts_sha256"] == fit_verify["fit_rollouts_sha256"]
    # Only metadata is scanned. No check, reserved or sealed labels/outputs read.
    excluded = {x["clip"] for x in previous["sources"]}
    def reservations(node):
        if isinstance(node, dict):
            split = str(node.get("split", "")).lower()
            if any(k in split for k in ("check", "reserv", "sealed")):
                excluded.update(x for x in strings(node) if x in source_names)
            for v in node.values(): reservations(v)
        elif isinstance(node, list):
            for v in node: reservations(v)
    mapping = {x["clip"]: x for x in source_mapping()}
    source_names = set(mapping)
    metadata = {}
    for path in sorted(FIT.parent.glob("**/protocol.json")):
        reservations(read(path))
        metadata[str(path.relative_to(ROOT))] = sha(path)
    pool = [x for x in fit_protocol["selected_clips"] if x["split"] == "fit" and x["speaker"] in (1, 3) and x["clip"] not in excluded]
    salt = "E149-shared-speaker-replication-v1"
    clips = []
    for speaker in (1, 3):
        candidates = sorted([x for x in pool if x["speaker"] == speaker], key=lambda x: hashlib.sha256((salt+"|"+x["clip"]).encode()).hexdigest())
        assert candidates
        clip = candidates[0]
        assert all(clip[k] == mapping[clip["clip"]][k] for k in ("start", "count", "speaker"))
        assert clip["window_indices"] == list(range(clip["start"]+10, clip["start"]+26))
        clips.append(clip)
    result = {"status": "FROZEN_BEFORE_SELECTED_LABELS_AND_NEW_MODEL_OUTPUTS", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_rule": "E127 already-open fit clips only; exclude all check/reserved metadata and E148 sources; lowest SHA256(salt|clip) per shared speaker 2/4",
        "salt": salt, "eligible_pool": [x["clip"] for x in pool], "selected_clips": clips,
        "coverage_preflight": "PASS; IDs2/4 accepted and IDs1/2/3/4 rejected", "shared_ids": [2, 4],
        "bindings": {str(p.relative_to(ROOT)): sha(p) for p in (FIT / "protocol.json", FIT / "fit_run.json", FIT / "fit_verification.json", PRIOR / "speaker_audit.json")},
        "reservation_protocol_hashes": metadata,
        "directional_hypotheses": {"reference": "official versus E9 only; E140 rejected reference, no promotion",
            "metrics": ["arm jerk ratio closer to 1", "arm amplitude ratio closer to 1", "face coefficient RMSE lower"],
            "ratio_distance": "abs(log(ratio)); smaller is better, zero is exact GT energy",
            "rule": "Each of three hypotheses requires pooled improvement and improvement in at least 3 of 4 clip-seed pairs; all three needed for directional replication. Strict ties do not win.",
            "guardrails": "Report all pose, finger, side-specific, matched-derivative, amplitude and two-seed-distance regressions; directional replication is not overall quality acceptance or training GO."},
        "seeds": list(SEEDS), "frames": [100, 280], "training_updates": 0,
        "script_hashes": {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ROOT / "assets/analyze_official_shared_speakers.py", ROOT / "assets/render_official_shared_speakers.py")}}
    assert not (OUT / "selection.json").exists()
    write("selection.json", result)
    return result


def load_selected_cache(clips):
    import torch
    import run_v5_hand_field_preservation_remote_v1 as r
    opt = r.make_options(read(CFG), "shared_speaker_replication", read(CFG)["lr"])
    opt.mode = "test"
    train = r.p.BeatDataset(opt, "train", build_cache=False)
    assert len(train) == 38468
    batches = [torch.utils.data.default_collate([train[x["window_indices"][wi]] for x in clips]) for wi in range(16)]
    bank = {key: np.stack([b[field].numpy() for b in batches], axis=1) for key, field in
        (("audio", "audio"), ("mel", "aud_feat"), ("hubert", "pretrain_aud_feat"), ("speaker", "id"))}
    bank.update(target=np.stack([torch.cat((b["pose_axis_angle"], b["facial"]), -1).numpy() for b in batches], axis=1),
        aa_mean=train.mean_pose_axis_angle, aa_std=np.maximum(train.std_pose_axis_angle, .01),
        face_mean=np.load(r.CACHE / "train/facial52/json_mean.npy"), face_std=np.load(r.CACHE / "train/facial52/json_std.npy"))
    assert bank["speaker"].shape == (COUNT, 16, 1)
    np.testing.assert_array_equal(bank["target"][:, 1:, :24], bank["target"][:, :-1, 10:34])
    return bank


def prepare():
    from scipy.spatial.transform import Rotation
    import soundfile as sf
    from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_CHANNELS, CANONICAL_SPINE_NECK_141_JOINTS
    from assets.sync_v1_bvh_export import read_full_bvh
    assert not (OUT / "protocol.json").exists(), "Preserve frozen protocol"
    old = read(PRIOR / "protocol.json")
    assert read(PRIOR / "verification.json")["status"] == "PASS"
    selection = select_open_sources()
    clips = selection["selected_clips"]
    for rel, digest in old["production_source_hashes"].items():
        assert sha(ROOT / rel) == digest, rel
    for m in ("e9", "gesture_only"):
        assert sha(old["checkpoint_paths"][m]) == old["checkpoint_sha256"][m]
    bank = load_selected_cache(clips)
    assert bank["target"].shape == (COUNT, 16, 34, 192)
    target = np.concatenate([bank["target"][:, :15, :10].reshape(COUNT, 150, 192), bank["target"][:, 15]], axis=1)
    for wi in range(16):
        np.testing.assert_array_equal(target[:, wi*10:wi*10+34], bank["target"][:, wi])
    tree = ast.parse((UP / "source/datasets/data_tools.py").read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "joints_list" for t in n.targets))
    layout = ast.literal_eval(node.value)
    channels = [i for n, width in layout["spine_neck_141"].items() for i in range(layout["beat_joints"][n][1]-width, layout["beat_joints"][n][1])]
    assert channels == list(CANONICAL_SPINE_NECK_141_CHANNELS)
    assert list(layout["spine_neck_141"]) == list(CANONICAL_SPINE_NECK_141_JOINTS)
    manifest_path = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train/temporal_alignment_manifest.json"
    manifest = read(manifest_path)
    sources, rotation_gt, face_gt = [], [], []
    for ci, c in enumerate(clips):
        item = next(x for x in manifest["clips"] if x["clip"] == c["clip"])
        bvh = ROOT / item["source"]["motion_path"]
        wav, facial = bvh.with_suffix(".wav"), bvh.with_suffix(".json")
        hierarchy, raw, fps = read_full_bvh(bvh)
        start = (c["window_indices"][0]-c["start"])*10
        assert start == 100 and int(bank["speaker"][ci, 0, 0]) == c["speaker"] == int(c["clip"].split("_")[0])-1
        raw_frames = raw[np.rint((start+np.arange(184))*fps/15).astype(int)]
        gt = Rotation.from_euler("XYZ", raw_frames[:, channels].reshape(-1, 3), degrees=True)
        aa = target[ci, :, :141]*bank["aa_std"]+bank["aa_mean"]
        err = np.rad2deg((gt.inv()*Rotation.from_rotvec(aa.reshape(-1, 3))).magnitude())
        assert err.max() < .001, (c["clip"], err.max())
        payload = read(facial)
        ts = np.array([x["time"] for x in payload["frames"]])
        weights = np.array([x["weights"] for x in payload["frames"]])
        assert weights.shape[1] == 51 and np.all(np.diff(ts) > 0)
        face = np.stack([np.interp((start+np.arange(184))/15, ts, weights[:, k]) for k in range(51)], axis=-1)
        decoded = target[ci, :, 141:]*bank["face_std"]+bank["face_mean"]
        face_error = float(np.max(np.abs(face-decoded)))
        assert face_error < 1e-6, (c["clip"], face_error)
        wave, rate = sf.read(wav, dtype="float32")
        assert rate == 16000 and wave.ndim == 1
        for wi in range(16):
            offset = int((start+10*wi)/15*rate)
            np.testing.assert_allclose(wave[offset:offset+36266], bank["audio"][ci, wi], rtol=0, atol=1e-7)
        OUT.mkdir(parents=True, exist_ok=True)
        offset = int(start/15*rate)
        sf.write(OUT / (c["clip"]+".wav"), wave[offset:offset+192000], rate, subtype="PCM_16")
        sources.append({**c, "source_start_frame15": start, "common_frames": 180,
            "bvh": str(bvh.relative_to(ROOT)), "wave": str(wav.relative_to(ROOT)), "face": str(facial.relative_to(ROOT)),
            "sha256": {str(p.relative_to(ROOT)): sha(p) for p in (bvh, wav, facial)},
            "rotation_gt_max_error_deg": float(err.max()), "face_gt_max_abs_error": face_error,
            "audio_all16windows_match_raw": True})
        rotation_gt.append(gt.as_rotvec().reshape(184, 141))
        face_gt.append(face)
    official_stats = UP / "stats/data/BEAT/beat_cache/beat_4english_15_141/train"
    np.savez_compressed(OUT / "inputs.npz", **bank, target_joined=target,
        raw_gt_axis_angle=np.array(rotation_gt), raw_gt_face=np.array(face_gt),
        official_aa_mean=np.load(official_stats / "axis_angle_mean.npy"), official_aa_std=np.load(official_stats / "axis_angle_std.npy"),
        official_face_mean=np.load(official_stats / "facial52/json_mean.npy"), official_face_std=np.load(official_stats / "facial52/json_std.npy"))
    scripts = [Path(__file__), ROOT / "assets/analyze_official_shared_speakers.py", ROOT / "assets/analyze_official_diffsheg_pair.py", ROOT / "assets/audit_official_diffsheg_speakers.py", ROOT / "assets/render_official_shared_speakers.py"]
    protocol = {"experiment": "E-149", "status": "FROZEN_BEFORE_NEW_MODEL_OUTPUTS", "sources": sources,
        "seed_bases": SEEDS, "batch_size": COUNT, "joint_names": list(CANONICAL_SPINE_NECK_141_JOINTS), "bvh_channels": channels,
        "input_sha256": sha(OUT / "inputs.npz"), "prior_protocol_sha256": sha(PRIOR / "protocol.json"), "selection_sha256": sha(OUT / "selection.json"),
        "selection": selection, "checkpoint_paths": old["checkpoint_paths"], "checkpoint_sha256": old["checkpoint_sha256"],
        "model_sha256": old["model_sha256"], "production_source_hashes": old["production_source_hashes"],
        "official_checkpoint_sha256": read(SMOKE / "checkpoint_identity.json")["checkpoint_sha256"],
        "official_source_manifest_sha256": sha(SMOKE / "preparation_manifest.json"), "config_sha256": sha(CFG),
        "script_hashes": {str(p.relative_to(ROOT)): sha(p) for p in scripts},
        "sampling": {"official": "unmodified upstream FOPPAS DDIM25/jump3/n_sample2/nativeBlend; starts0,30,60,90,120,150; emits184, evaluates first180",
            "fm": "unchanged RK4/50, 20 known+10 commit+4 lookahead, no added smoothing; starts0..150 every10; commits180",
            "noise": "seed_base+physical_start/10; same starting seeds do not imply equal random trajectories across samplers",
            "conditioning": "same selected train cached mel/16k HuBERT and speaker on same-start windows; native per-window features, not a continuous global HuBERT stream",
            "scope": "official model and sampler under paired cache conditions; not the 22.05k custom-audio recipe from E147"},
        "metrics": {"support": "each 180-frame chain, then paired clip/seed summaries; first30 and later150 separate",
            "pose": "SO3 geodesic RMS degrees; all/arms/fingers/left/right",
            "dynamics": "15fps local angular velocity, second differences of velocity as discrete jerk; absolute RMS, GT ratios and matched error",
            "amplitude": "RMS rotation displacement from first frame of each fixed30-frame block, with GT ratio",
            "boundaries": "jerk stencils crossing union of FM/FOPPAS commits30,40,...170; identical physical supports for all models",
            "face": "raw coefficient RMSE, speed, jerk, block amplitude; no facial mesh claim",
            "diversity": "two-seed physical pose/face distance by clip; descriptive, no confidence interval from windows"},
        "resource_caps": {"fm_seconds": 660, "official_seconds": 240, "new_fm_windows": 128, "fm_replay_windows": 4,
            "new_official_windows": 24, "official_replay_windows": 2, "max_allocated_mib": 4096, "training_updates": 0},
        "limits": "Two previously opened E127 fit training clips, different from E148, two seeds, unequal training budgets/data provenance, no causal diffusion-vs-FM claim or final validation; E140 remains rejected. No sealed/reserved data, tuning, checkpoint promotion or server use."}
    protocol["directional_hypotheses"] = selection["directional_hypotheses"]
    write("protocol.json", protocol)
    write("visual_protocol.json", {"clip_indices": [0, 1], "seed": SEEDS[0], "renderer_sha256": sha(ROOT / "assets/render_official_shared_speakers.py"), "helper_sha256": sha(ROOT / "assets/render_v5_memorization_review.py"), "limit": "Both predetermined clips; same root/legs and wrist-local hands, no smoothing or face mesh."})
    print(json.dumps({"status": "PREPARED", "sources": [{k: c[k] for k in ("clip", "rotation_gt_max_error_deg", "face_gt_max_abs_error", "audio_all16windows_match_raw")} for c in sources]}), flush=True)


def start_worker(label):
    import torch
    protocol = read(OUT / "protocol.json")
    assert sha(OUT / "selection.json") == protocol["selection_sha256"]
    assert [x["speaker"]+1 for x in protocol["sources"]] == [2, 4]
    with (OUT / (label+"_started.json")).open("x") as stream:
        json.dump({"pid": os.getpid(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, stream)
    assert not (OUT / (label+"_report.json")).exists(), "Preserve completed worker"
    for rel, digest in protocol["script_hashes"].items():
        assert sha(ROOT / rel) == digest, rel
    assert sha(OUT / "inputs.npz") == protocol["input_sha256"]
    assert torch.cuda.mem_get_info()[0] >= 6*2**30
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    return protocol, dict(np.load(OUT / "inputs.npz", allow_pickle=False)), time.monotonic()


def budget(protocol, start, label):
    import torch
    assert time.monotonic()-start < protocol["resource_caps"][label+"_seconds"]
    assert torch.cuda.max_memory_allocated()/2**20 < protocol["resource_caps"]["max_allocated_mib"]


def official():
    import types
    import run_official_diffsheg_baseline as u
    torch = u.torch
    protocol, bank, start = start_worker("official")
    manifest = read(SMOKE / "preparation_manifest.json")
    assert sha(SMOKE / "preparation_manifest.json") == protocol["official_source_manifest_sha256"]
    for rel, digest in manifest["source_files"].items():
        assert sha(UP / "source" / rel) == digest, rel
    ckpt = UP / "fgd_best.tar"
    assert sha(ckpt) == protocol["official_checkpoint_sha256"]
    options = read(SMOKE / "protocol.json")["options"]
    options["device"] = torch.device("cuda:0")
    opt = types.SimpleNamespace(**options)
    model = u.UniDiffuser(opt=opt, input_feats=192, audio_dim=128, aud_latent_dim=opt.audio_latent_dim, style_dim=30,
        num_frames=34, num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)["encoder"]
    unused = {f"encoder_aud.feat_proj.{i}.{k}" for i in (0, 1, 3) for k in ("weight", "bias")}
    assert set(state)-set(model.state_dict()) == unused
    model.load_state_dict({k: v for k, v in state.items() if k not in unused}, strict=True)
    del state
    model = model.to(opt.device).eval().requires_grad_(False)
    diffusion = u.SpacedDiffusion(use_timesteps=u.space_timesteps(1000, "ddim25"), opt=opt,
        betas=u.get_named_beta_schedule("linear", 1000), model_mean_type=u.ModelMeanType.EPSILON,
        model_var_type=u.ModelVarType.FIXED_SMALL, loss_type=u.LossType.MSE, rescale_timesteps=False)
    runner = types.SimpleNamespace(opt=opt, device=opt.device, encoder=model, diffusion_ddim_val=diffusion)
    runner.generate_batch = types.MethodType(u.upstream_functions()["generate_batch"], runner)
    person = u.F.one_hot(torch.from_numpy(bank["speaker"][:, 0, 0]).long().to(opt.device), 30).float()
    calls = []
    hook = model.register_forward_pre_hook(lambda m, a: calls.append(int(a[1][0])))
    def sample(seed, wi, previous):
        budget(protocol, start, "official")
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        known = torch.zeros(COUNT, 34, 192, device=opt.device)
        mask = torch.zeros_like(known, dtype=torch.bool)
        if previous is not None:
            known[:, :4] = previous[:, -4:]; mask[:, :4] = True
        with torch.no_grad():
            pred = runner.generate_batch(torch.from_numpy(bank["mel"][:, wi]).to(opt.device), person, 192,
                {"pretrain_aud_feat": torch.from_numpy(bank["hubert"][:, wi]).to(opt.device)}, {"gt": known, "outpainting_mask": mask})
        assert torch.isfinite(pred).all()
        return pred
    rows, nfe = [], []
    for seed in SEEDS:
        previous = None; sequence = []; counts = []
        for wi in range(0, 16, 3):
            before = len(calls)
            previous = sample(seed+wi, wi, previous)
            sequence.append(previous.cpu().numpy()); counts.append(len(calls)-before)
            print(json.dumps({"model": "official", "seed": seed, "window": wi//3, "elapsed": time.monotonic()-start}), flush=True)
        rows.append(np.stack(sequence, axis=1)); nfe.append(counts)
    replay = sample(SEEDS[0], 0, None).cpu().numpy()
    np.testing.assert_array_equal(replay, rows[0][:, 0])
    hook.remove()
    np.savez_compressed(OUT / "official_outputs.npz", seed144123=rows[0], seed244123=rows[1])
    assert sha(ckpt) == protocol["official_checkpoint_sha256"]
    budget(protocol, start, "official")
    write("official_report.json", {"status": "PASS", "seconds": time.monotonic()-start, "new_windows": 24, "replay_windows": 2,
        "same_device_replay_equal": True, "nfe_per_batch_window": nfe, "output_sha256": sha(OUT / "official_outputs.npz"),
        "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20, "training_updates": 0, "checkpoint_unchanged": True})


def fm():
    import gc
    import torch
    import run_v5_hand_field_preservation_remote_v1 as r
    protocol, bank, start = start_worker("fm")
    assert r.sources() == protocol["production_source_hashes"]
    assert sha(CFG) == protocol["config_sha256"]
    cfg = read(CFG); outputs = {}; checks = []
    for label in ("e9", "gesture_only"):
        ckpt = Path(protocol["checkpoint_paths"][label]); assert sha(ckpt) == protocol["checkpoint_sha256"][label]
        opt = r.make_options(cfg, "official_pair", cfg["lr"]); opt.mode = "test"
        trainer = r.p.construct(opt)
        state = torch.load(str(ckpt), map_location="cpu", mmap=True)
        trainer.encoder.load_state_dict(state["encoder"], strict=True); del state
        assert r.nested_hash(trainer.encoder.state_dict()) == protocol["model_sha256"][label]
        trainer.eval_mode()
        def sample(seed, wi, prefix):
            budget(protocol, start, "fm"); r.seed(seed)
            context = torch.zeros(COUNT, 34, 192, device=opt.device); mask = torch.zeros_like(context, dtype=torch.bool)
            if prefix is not None:
                context[:, :20] = torch.from_numpy(prefix).to(opt.device); mask[:, :20] = True
            condition = {"gt": context, "outpainting_mask": mask}
            with torch.no_grad():
                pred = trainer.diffusion.sample_with_inpaint(trainer.encoder, (COUNT, 34, 192), model_kwargs={
                    "audio_emb": torch.from_numpy(bank["mel"][:, wi]).to(opt.device), "length": torch.full((COUNT,), 34, dtype=torch.long, device=opt.device),
                    "person_id": trainer.one_hot(torch.from_numpy(bank["speaker"][:, wi]), opt.speaker_dim).to(opt.device),
                    "add_cond": {"pretrain_aud_feat": torch.from_numpy(bank["hubert"][:, wi]).to(opt.device)}, "y": condition, "pe_type": opt.PE},
                    inpaint_dict=condition, progress=False, device=opt.device)
            assert torch.isfinite(pred).all()
            if prefix is not None: assert torch.equal(pred[:, :20], context[:, :20])
            return pred.cpu().numpy()
        seed_outputs = {}
        for seed in SEEDS:
            previous = None; rows = []
            for wi in range(16):
                previous = sample(seed+wi, wi, None if previous is None else previous[:, 10:30])
                rows.append(previous)
                print(json.dumps({"model": label, "seed": seed, "window": wi, "elapsed": time.monotonic()-start}), flush=True)
            seed_outputs["seed"+str(seed)] = np.stack(rows, axis=1)
        replay = sample(SEEDS[0], 0, None)
        np.testing.assert_array_equal(replay, seed_outputs["seed"+str(SEEDS[0])][:, 0])
        outputs[label] = np.stack(list(seed_outputs.values()))
        assert r.nested_hash(trainer.encoder.state_dict()) == protocol["model_sha256"][label]
        assert all(p.grad is None for p in trainer.encoder.parameters())
        np.savez_compressed(OUT / (label+"_outputs.npz"), **seed_outputs)
        checks.append({"model": label, "same_device_replay_equal": True, "state_unchanged": True, "output_sha256": sha(OUT / (label+"_outputs.npz"))})
        del trainer, previous; gc.collect(); torch.cuda.empty_cache()
    np.testing.assert_array_equal(outputs["e9"][..., 141:], outputs["gesture_only"][..., 141:])
    budget(protocol, start, "fm")
    write("fm_report.json", {"status": "PASS", "seconds": time.monotonic()-start, "new_windows": 128, "replay_windows": 4,
        "models": checks, "same_face_all_models": True, "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20, "training_updates": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("prepare", "official", "fm"))
    globals()[parser.parse_args().phase]()
