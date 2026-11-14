"""E150: immutable-source, observational FOPPAS replay of E149 window120.

Four batch-two calls: plain and traced replay for each existing seed. No new
random seeds, counterfactual model changes, training, smoothing or cache access.
"""
import argparse
import importlib.util
import json
import os
import time
import types
from pathlib import Path
import numpy as np
import compare_official_shared_speakers as c

OUT = c.ROOT / "bvh_output/official_diffsheg/official_jump_trace_v1"
SEEDS = (144123, 244123)


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def converter():
    path = c.UP / "source/datasets/rotation_converter.py"
    spec = importlib.util.spec_from_file_location("e150_official_converter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare():
    import torch
    from scipy.spatial.transform import Rotation
    from audit_official_diffsheg_speakers import require_shared_speakers
    assert not OUT.exists(), "Do not overwrite an existing experiment"
    prior = c.read(c.OUT / "protocol.json")
    audit = c.read(c.PRIOR / "speaker_audit.json")
    assert require_shared_speakers([x["speaker"] for x in prior["sources"]], audit) == [2, 4]
    assert c.read(c.OUT / "completion.json")["status"] == "COMPLETE"
    assert c.sha(c.OUT / "inputs.npz") == prior["input_sha256"]
    assert c.sha(c.OUT / "official_outputs.npz") == c.read(c.OUT / "official_report.json")["output_sha256"]
    manifest = c.read(c.SMOKE / "preparation_manifest.json")
    for rel, digest in manifest["source_files"].items(): assert c.sha(c.UP / "source" / rel) == digest
    for rel, digest in manifest["stats_files"].items(): assert c.sha(c.UP / "stats" / rel) == digest
    assert c.sha(c.UP / "fgd_best.tar") == prior["official_checkpoint_sha256"]
    stats_dir = c.UP / "stats/data/BEAT/beat_cache/beat_4english_15_141/train"
    bank = dict(np.load(c.OUT / "inputs.npz", allow_pickle=False))
    for key, rel in (("aa_mean", "axis_angle_mean.npy"), ("aa_std", "axis_angle_std.npy"), ("face_mean", "facial52/json_mean.npy"), ("face_std", "facial52/json_std.npy")):
        np.testing.assert_array_equal(bank["official_"+key], np.load(stats_dir / rel))
    windows = np.load(c.OUT / "official_outputs.npz", allow_pickle=False)
    physical = np.load(c.OUT / "physical_outputs.npz", allow_pickle=False)
    cvt = converter()
    joint = prior["joint_names"].index("LArm1")
    sl = slice(joint*3, joint*3+3)
    rows = []
    for seed in SEEDS:
        aa = windows["seed"+str(seed)][:, 4, :, :141]*bank["official_aa_std"]+bank["official_aa_mean"]
        np.testing.assert_array_equal(aa[:, :30], physical[f"official_{seed}_aa"][:, 120:150])
        native = cvt.axis_angle_to_matrix(torch.from_numpy(aa.reshape(-1, 3))).numpy()
        scipy = Rotation.from_rotvec(aa.reshape(-1, 3)).as_matrix()
        np.testing.assert_allclose(native, scipy, atol=1e-12, rtol=1e-12)
        principal = Rotation.from_rotvec(aa.reshape(-1, 3)).as_rotvec().reshape(2, 34, 141)
        a = Rotation.from_rotvec(aa[1, 18:20, sl]); b = Rotation.from_rotvec(principal[1, 18:20, sl])
        angle = float(np.rad2deg((a[0].inv()*a[1]).magnitude()))
        pangle = float(np.rad2deg((b[0].inv()*b[1]).magnitude()))
        assert abs(angle-pangle) < 1e-9
        # The 139->140 raw chart jump is distinct from the 138->139 physical jump.
        adjacent = Rotation.from_rotvec(aa[1, 19:21, sl])
        rows.append({"seed": seed, "physical_138_to_139_deg": angle, "after_principal_reexpression_deg": pangle,
            "raw_139_to_140_vector_distance_rad": float(np.linalg.norm(aa[1, 20, sl]-aa[1, 19, sl])),
            "physical_139_to_140_deg": float(np.rad2deg((adjacent[0].inv()*adjacent[1]).magnitude())),
            "rotvec_frames135_to142": aa[1, 15:23, sl].tolist()})
    euler = torch.zeros(2, 3, dtype=torch.float64)
    euler[:, 1] = torch.deg2rad(torch.tensor([-89.9, -90.1], dtype=torch.float64))
    legacy = cvt.euler_angles_to_axis_angle(euler, "XYZ").numpy()
    rotations = Rotation.from_rotvec(legacy)
    synthetic = {"input_y_euler_deg": [-89.9, -90.1], "legacy_rotvec_y_deg": np.rad2deg(legacy[:, 1]).tolist(),
        "euclidean_difference_deg": float(np.rad2deg(np.linalg.norm(legacy[1]-legacy[0]))),
        "physical_difference_deg": float(np.rad2deg((rotations[0].inv()*rotations[1]).magnitude()))}
    assert abs(synthetic["euclidean_difference_deg"]-359.8) < 1e-8
    assert abs(synthetic["physical_difference_deg"]-.2) < 1e-8
    write("archive_audit.json", {"status": "PASS", "joint": "LArm1", "joint_index": joint,
        "official_mean": bank["official_aa_mean"][sl].tolist(), "official_std": bank["official_aa_std"][sl].tolist(),
        "native_and_scipy_decoder_equal": True, "raw_window_and_committed_output_equal": True,
        "matching_official_statistics": True, "synthetic_legacy_chart": synthetic, "archived_windows": rows,
        "limits": "Chart discontinuity is a verified representation property, not proof it caused this generated physical flip. Principal reexpression preserves physical rotations and cannot repair the flip."})
    files = [c.OUT / name for name in ("protocol.json", "inputs.npz", "official_outputs.npz", "official_report.json", "physical_outputs.npz", "completion.json")]
    files += [c.SMOKE / "protocol.json", c.SMOKE / "preparation_manifest.json", Path(__file__), c.ROOT / "assets/analyze_official_jump_trace.py", c.ROOT / "assets/run_official_diffsheg_baseline.py"]
    write("protocol.json", {"experiment": "E-150", "status": "FROZEN_BEFORE_REPLAY", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prior_experiment": "E-149", "source_clips": [x["clip"] for x in prior["sources"]], "speaker_ids": [2, 4],
        "seed_bases": list(SEEDS), "batch_size": 2, "physical_window_start": 120, "cache_window_index": 12, "saved_output_window_index": 4,
        "prefix": "Both batch rows' archived native prior window3 last4 frames; identical to original sequential call",
        "replay_rng": "seed_base+12; preserve both batch rows to reproduce noise and kernel shape",
        "calls": "For each seed: unchanged plain call, then observation-only instrumented call; both must match archived entire 2x34x192 exactly; same final RNG states",
        "capture": "Full normalized latent input, model epsilon, pred_xstart, post-DDIM/RePaint sample for each denoise call and before/after undo; no tensor edits or RNG sampling in observers",
        "analysis": ["Verify x0 from epsilon and DDIM eta0 affine step numerically from stored coefficients; separate prefix-only RePaint from unknown-frame sample",
            "Track fixed LArm1 local18->19 and17->18 physical angles for both speakers/seeds across steps; do not select a favorable output or threshold",
            "Compare final x0 and returned sample outside first4; locate final jump before/after representation decoding, prefix blend and stream stitching",
            "Report raw/principal rotvec trajectories alongside SO3 to distinguish harmless 2pi reexpression from actual rotations; no repair or causal chart claim"] ,
        "bindings": {str(p.relative_to(c.ROOT)): c.sha(p) for p in files}, "archive_audit_sha256": c.sha(OUT / "archive_audit.json"),
        "checkpoint_sha256": prior["official_checkpoint_sha256"], "budget": {"max_batch_calls": 4, "max_window_calls": 8, "max_seconds": 180, "max_allocated_mib": 4096, "min_free_gib": 6, "training_updates": 0},
        "stop": "Stop and preserve evidence on any source/stat/checkpoint/archived-replay/RNG/finite/budget failure; no retry or sampler tuning.",
        "limits": "Observed adverse case and existing companion/seed controls; mechanism localization, not independent quality validation. No server, sealed data, defaults or training changes."})
    print(json.dumps({"status": "PREPARED", "archive_audit": rows, "synthetic": synthetic}), flush=True)


def run():
    import run_official_diffsheg_baseline as u
    torch = u.torch
    protocol = c.read(OUT / "protocol.json")
    for rel, digest in protocol["bindings"].items(): assert c.sha(c.ROOT / rel) == digest, rel
    with (OUT / "run_started.json").open("x") as f: json.dump({"pid": os.getpid()}, f)
    started = time.monotonic()
    assert torch.cuda.mem_get_info()[0] >= protocol["budget"]["min_free_gib"]*2**30
    torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.35)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    manifest = c.read(c.SMOKE / "preparation_manifest.json")
    for rel, digest in manifest["source_files"].items(): assert c.sha(c.UP / "source" / rel) == digest
    options = c.read(c.SMOKE / "protocol.json")["options"]; options["device"] = torch.device("cuda:0")
    opt = types.SimpleNamespace(**options)
    model = u.UniDiffuser(opt=opt, input_feats=192, audio_dim=128, aud_latent_dim=opt.audio_latent_dim, style_dim=30,
        num_frames=34, num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    ckpt = c.UP / "fgd_best.tar"; assert c.sha(ckpt) == protocol["checkpoint_sha256"]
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
    bank = dict(np.load(c.OUT / "inputs.npz", allow_pickle=False))
    archived = dict(np.load(c.OUT / "official_outputs.npz", allow_pickle=False))
    person = u.F.one_hot(torch.from_numpy(bank["speaker"][:, 0, 0]).long().to(opt.device), 30).float()
    active = False; events = []; denoises = []; undos = []; forward_rows = []; step_counts = []; calls = 0
    as_np = lambda value: value.detach().cpu().numpy().copy()
    original_pm, original_ddim, original_undo = diffusion.p_mean_variance, diffusion.ddim_sample, diffusion.undo
    def forward_hook(module, args, output):
        step_counts.append(int(args[1][0]))
        if active: forward_rows.append(as_np(output))
    hook = model.register_forward_hook(forward_hook)
    def pm_observer(*args, **kwargs):
        x, t = args[1], args[2]
        if active:
            assert kwargs.get("clip_denoised") is False and kwargs.get("denoised_fn") is None
            xin = as_np(x)
        out = original_pm(*args, **kwargs)
        if active:
            denoises.append({"t": int(t[0]), "input": xin, "epsilon": forward_rows[-1], "pred_xstart": as_np(out["pred_xstart"])})
        return out
    def ddim_observer(*args, **kwargs):
        out = original_ddim(*args, **kwargs)
        if active:
            denoises[-1]["sample"] = as_np(out["sample"])
            np.testing.assert_array_equal(denoises[-1]["pred_xstart"], as_np(out["pred_xstart"]))
            events.append({"type": "denoise", "index": len(denoises)-1, "t": denoises[-1]["t"]})
        return out
    def undo_observer(*args, **kwargs):
        before = as_np(args[1]) if active else None
        out = original_undo(*args, **kwargs)
        if active:
            t = int(kwargs["t"][0]); undos.append({"t": t, "input": before, "sample": as_np(out)})
            events.append({"type": "undo", "index": len(undos)-1, "t": t})
        return out
    diffusion.p_mean_variance, diffusion.ddim_sample, diffusion.undo = pm_observer, ddim_observer, undo_observer
    reports = []
    def sample(seed):
        nonlocal calls
        assert calls < 4 and time.monotonic()-started < protocol["budget"]["max_seconds"]
        torch.manual_seed(seed+12); torch.cuda.manual_seed_all(seed+12)
        known = torch.zeros(2, 34, 192, device=opt.device); mask = torch.zeros_like(known, dtype=torch.bool)
        known[:, :4] = torch.from_numpy(archived["seed"+str(seed)][:, 3, -4:]).to(opt.device); mask[:, :4] = True
        with torch.no_grad():
            pred = runner.generate_batch(torch.from_numpy(bank["mel"][:, 12]).to(opt.device), person, 192,
                {"pretrain_aud_feat": torch.from_numpy(bank["hubert"][:, 12]).to(opt.device)}, {"gt": known, "outpainting_mask": mask})
        calls += 1
        assert torch.isfinite(pred).all()
        assert torch.cuda.max_memory_allocated()/2**20 < protocol["budget"]["max_allocated_mib"]
        return as_np(pred), (as_np(torch.get_rng_state()), as_np(torch.cuda.get_rng_state()))
    for seed in SEEDS:
        active = False; step_counts.clear()
        plain, plain_rng = sample(seed)
        np.testing.assert_array_equal(plain, archived["seed"+str(seed)][:, 4])
        plain_steps = list(step_counts)
        active = True; events.clear(); denoises.clear(); undos.clear(); forward_rows.clear(); step_counts.clear()
        traced, trace_rng = sample(seed)
        np.testing.assert_array_equal(traced, plain)
        for a, b in zip(plain_rng, trace_rng): np.testing.assert_array_equal(a, b)
        assert plain_steps == step_counts and len(denoises) == len(forward_rows) == 27 and len(undos) == 12
        assert denoises[-1]["t"] == 0
        np.testing.assert_array_equal(traced[:, 4:], denoises[-1]["pred_xstart"][:, 4:])
        data = {key: np.stack([row[key] for row in denoises]) for key in ("input", "epsilon", "pred_xstart", "sample")}
        data.update(undo_input=np.stack([row["input"] for row in undos]), undo_sample=np.stack([row["sample"] for row in undos]),
            t=np.array([row["t"] for row in denoises]), undo_t=np.array([row["t"] for row in undos]),
            alpha_prev=diffusion.alphas_cumprod_prev, recip_alpha=diffusion.sqrt_recip_alphas_cumprod, recipm1_alpha=diffusion.sqrt_recipm1_alphas_cumprod,
            plain=plain, traced=traced)
        name = f"trace_{seed}.npz"; np.savez_compressed(OUT / name, **data)
        reports.append({"seed": seed, "archive_replay_exact": True, "instrumentation_replay_exact": True, "final_rng_equal": True,
            "nfe": len(plain_steps), "network_timesteps": plain_steps, "events": list(events), "trace_sha256": c.sha(OUT / name)})
        print(json.dumps({"seed": seed, "status": "EXACT_REPLAY_AND_TRACE_PASS", "denoises": 27, "undos": 12, "elapsed": time.monotonic()-started}), flush=True)
    hook.remove()
    assert all(p.grad is None for p in model.parameters())
    assert c.sha(ckpt) == protocol["checkpoint_sha256"]
    # Compare every active tensor against the checkpoint, not only its file hash.
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)["encoder"]
    for name, value in model.state_dict().items(): assert torch.equal(value.cpu(), state[name]), name
    assert calls == 4 and time.monotonic()-started < protocol["budget"]["max_seconds"]
    write("run_report.json", {"status": "PASS", "seconds": time.monotonic()-started, "batch_calls": calls, "window_calls": calls*2,
        "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20, "model_state_unchanged": True, "training_updates": 0, "replays": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=("prepare", "run"))
    globals()[parser.parse_args().phase]()
