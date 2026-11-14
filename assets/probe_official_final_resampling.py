"""E151: one fixed-state final-resampling intervention, with real next-window feedback."""
import argparse
import json
import os
import time
import types
from pathlib import Path
import numpy as np
import compare_official_shared_speakers as c
import trace_official_diffsheg_jump as prior

OUT = c.ROOT / "bvh_output/official_diffsheg/final_resampling_counterfactual_v1"
SEEDS = (144123, 244123)


def write(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def prepare():
    from audit_official_diffsheg_speakers import require_shared_speakers
    assert not OUT.exists(), "Preserve prior experiment"
    p = c.read(c.OUT / "protocol.json")
    assert require_shared_speakers([x["speaker"] for x in p["sources"]], c.read(c.PRIOR / "speaker_audit.json")) == [2, 4]
    assert c.read(prior.OUT / "completion.json")["status"] == "COMPLETE"
    for base in (c.OUT, prior.OUT):
        for rel, h in c.read(base / "completion.json")["sha256"].items(): assert c.sha(base / rel) == h, rel
    runs = c.read(prior.OUT / "run_report.json")["replays"]
    suffix = []
    for r in runs:
        i = next(i for i, e in enumerate(r["events"]) if e["type"] == "denoise" and e["index"] == 22)
        events = r["events"][i+1:]
        assert [(e["type"], e["t"]) for e in events] == [("undo", 0), ("undo", 1), ("undo", 2), ("denoise", 3), ("denoise", 2), ("denoise", 1), ("denoise", 0)]
        suffix.append(events)
    assert suffix[0] == suffix[1]
    paths = [c.OUT / n for n in ("protocol.json", "inputs.npz", "official_outputs.npz", "official_report.json", "physical_outputs.npz", "metrics.json")]
    paths += [prior.OUT / n for n in ("protocol.json", "run_report.json", "analysis.json", "trace_144123.npz", "trace_244123.npz", "completion.json")]
    paths += [Path(__file__), c.ROOT / "assets/analyze_official_final_resampling.py", c.ROOT / "assets/verify_official_shared_speakers.py", c.ROOT / "assets/run_official_diffsheg_baseline.py", c.ROOT / "assets/compare_official_shared_speakers.py", c.ROOT / "assets/trace_official_diffsheg_jump.py", c.SMOKE / "protocol.json", c.SMOKE / "preparation_manifest.json"]
    write("protocol.json", {"experiment": "E-151", "status": "FROZEN_BEFORE_COUNTERFACTUAL_OUTPUTS", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": p["sources"], "seeds": list(SEEDS), "batch_size": 2, "fork": "window start120; E150 sample[22] after complete ddim t=1, local latent t=0; capture CPU/CUDA RNG immediately after return",
        "native_events": suffix[0], "direct_events": [{"type": "denoise", "t": 0}],
        "intervention": "Skip only this window's final re-noising/resampling cycle; unchanged upstream ddim_sample t0. No global no_resample, extra seeds, coefficient tuning or smoothing.",
        "controls": "Full window4 replay recovers exact archived fork and RNG. Native fork suffix matches each archived event, final output and final RNG exactly. Direct starts with identical state/prefix/RNG; its final RNG is allowed to differ.",
        "next_window": "For BOTH branches regenerate native window5(start150, cacheindex15), with own window4[-4:] and original seed_base+15. Native must match archive. Do not splice old window5 into changed branch.",
        "timeline": "Reuse unchanged first120 archived frames; commit branch window4 first30 plus recomputed window5 first30 = common180. Native FOPPAS4-frame prefix blending remains active.",
        "metrics": {"supports": ["full180", "affected60=120:180", "window4_all34", "window5_all34"],
            "groups": ["all", "arm", "left_arm", "right_arm", "finger", "left_finger", "right_finger", "face"],
            "quantities": "SO3 pose RMS, speed/jerk energy and matched error, amplitude, same union boundary/interior stencils, maximum arm/finger adjacent angle and two-seed distance; additionally full-sequence jerk stencils117..176 and real native seams120/150 to include entry effects",
            "amplitude": "Reference is first frame of each consecutive30-frame block; include final partial4-frame block in 34-frame window metrics. Identical support in both branches."},
        "screen_rule": {"scope": "Engineering screen on post-selected states; no generalization or default promotion even if PASS",
            "effect": "On Lawrence seed244123, fixed138->139 angle must fall at least50%, and max arm step plus arm jerk over affected60 must both decrease; all frames retained.",
            "guardrails": "For every clip/seed and full180/affected60: arm/left_arm/right_arm/finger/left_finger/right_finger pose and matched jerk, face RMSE and matched jerk, max arm/finger step may not increase >5%. Arm/finger/face speed and amplitude abs(log(GT ratio)) may not increase >0.05. Full-sequence arm/finger/face jerk RMS and matched error on stencils117..176 and each real native seam120/150 may not increase >5%. Whole180 two-seed distance in arm/finger/face may not fall >5% for either clip. Numerical comparison slack1e-8. These are engineering tolerances, not significance claims.",
            "stop": "Any failed guardrail closes this single candidate; no alternative thresholds, seeds or cycle counts on these cases. PASS only motivates an independently frozen broader open-data screen."},
        "budget": {"max_network_batch_calls": 172, "max_seconds": 180, "max_allocated_mib": 4096, "min_free_gib": 6, "training_updates": 0},
        "checkpoint_sha256": p["official_checkpoint_sha256"], "bindings": {str(path.relative_to(c.ROOT)): c.sha(path) for path in paths},
        "limits": "Two already-open clips and two old seeds, selected after observed failure. Intervention jointly removes re-noising and extra denoising evaluations, not an isolated noise-factor causal effect. This is a local official-sampler mechanism probe, not a complete new sampler, FM contribution, independent quality test or training admission. No server or sealed/reserved data."})
    print("E151_PREPARED", flush=True)


def run():
    import run_official_diffsheg_baseline as u
    torch = u.torch
    p = c.read(OUT / "protocol.json")
    for rel, h in p["bindings"].items(): assert c.sha(c.ROOT / rel) == h, rel
    with (OUT / "run_started.json").open("x") as f: json.dump({"pid": os.getpid()}, f)
    started = time.monotonic(); nfe = 0
    assert torch.cuda.mem_get_info()[0] >= p["budget"]["min_free_gib"]*2**30
    torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.35)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    manifest = c.read(c.SMOKE / "preparation_manifest.json")
    for rel, h in manifest["source_files"].items(): assert c.sha(c.UP / "source" / rel) == h
    options = c.read(c.SMOKE / "protocol.json")["options"]; options["device"] = torch.device("cuda:0")
    opt = types.SimpleNamespace(**options)
    assert not opt.same_overlap_noisy
    model = u.UniDiffuser(opt=opt, input_feats=192, audio_dim=128, aud_latent_dim=opt.audio_latent_dim, style_dim=30,
        num_frames=34, num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    ckpt = c.UP / "fgd_best.tar"; assert c.sha(ckpt) == p["checkpoint_sha256"]
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)["encoder"]
    extras = {f"encoder_aud.feat_proj.{i}.{k}" for i in (0, 1, 3) for k in ("weight", "bias")}
    assert set(state)-set(model.state_dict()) == extras
    model.load_state_dict({k: v for k, v in state.items() if k not in extras}, strict=True); del state
    model = model.to(opt.device).eval().requires_grad_(False)
    diffusion = u.SpacedDiffusion(use_timesteps=u.space_timesteps(1000, "ddim25"), opt=opt, betas=u.get_named_beta_schedule("linear", 1000),
        model_mean_type=u.ModelMeanType.EPSILON, model_var_type=u.ModelVarType.FIXED_SMALL, loss_type=u.LossType.MSE, rescale_timesteps=False)
    runner = types.SimpleNamespace(opt=opt, device=opt.device, encoder=model, diffusion_ddim_val=diffusion)
    runner.generate_batch = types.MethodType(u.upstream_functions()["generate_batch"], runner)
    def counted(module, args):
        nonlocal nfe
        nfe += 1
        assert nfe <= p["budget"]["max_network_batch_calls"]
        assert time.monotonic()-started < p["budget"]["max_seconds"]
    hook = model.register_forward_pre_hook(counted)
    bank = dict(np.load(c.OUT / "inputs.npz", allow_pickle=False))
    archive = dict(np.load(c.OUT / "official_outputs.npz", allow_pickle=False))
    person = u.F.one_hot(torch.from_numpy(bank["speaker"][:, 0, 0]).long().to(opt.device), 30).float()
    array = lambda t: t.detach().cpu().numpy().copy()
    def rng(): return (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone())
    def restore(pair): torch.set_rng_state(pair[0]); torch.cuda.set_rng_state(pair[1])
    def make_kwargs(wi, prefix):
        gt = torch.zeros(2, 34, 192, device=opt.device); mask = torch.zeros_like(gt, dtype=torch.bool)
        gt[:, :4] = torch.from_numpy(prefix).to(opt.device); mask[:, :4] = True
        return {"audio_emb": torch.from_numpy(bank["mel"][:, wi]).to(opt.device), "length": torch.full((2,), 34, dtype=torch.long, device=opt.device),
            "person_id": person, "add_cond": {"pretrain_aud_feat": torch.from_numpy(bank["hubert"][:, wi]).to(opt.device)}, "y": {"gt": gt, "outpainting_mask": mask}, "pe_type": opt.PE}
    def full_window(seed, wi, prefix):
        torch.manual_seed(seed+wi); torch.cuda.manual_seed_all(seed+wi)
        kw = make_kwargs(wi, prefix)
        result = runner.generate_batch(kw["audio_emb"], person, 192, kw["add_cond"], kw["y"])
        assert torch.isfinite(result).all()
        return result, kw
    original_ddim = diffusion.ddim_sample
    reports = []
    with torch.no_grad():
        for seed in SEEDS:
            saved = archive["seed"+str(seed)]
            trace = dict(np.load(prior.OUT / f"trace_{seed}.npz", allow_pickle=False))
            capture = {}; count = 0
            def observe(*args, **kwargs):
                nonlocal count
                out = original_ddim(*args, **kwargs)
                np.testing.assert_array_equal(array(out["sample"]), trace["sample"][count])
                if count == 22:
                    capture["state"] = out["sample"].clone(); capture["rng"] = rng()
                count += 1
                return out
            diffusion.ddim_sample = observe
            recovered, _ = full_window(seed, 12, saved[:, 3, -4:])
            original_end_rng = rng()
            diffusion.ddim_sample = original_ddim
            assert count == 27
            np.testing.assert_array_equal(array(recovered), saved[:, 4])
            np.testing.assert_array_equal(array(capture["state"]), trace["sample"][22])
            outputs = {"fork_state": array(capture["state"]), "fork_rng_cpu": array(capture["rng"][0]), "fork_rng_cuda": array(capture["rng"][1])}
            row = {"seed": seed, "full_replay_exact": True, "fork_state_exact": True, "branches": {}}
            for label, events in (("native", p["native_events"]), ("direct", p["direct_events"])):
                restore(capture["rng"]); latent = capture["state"].clone(); kw = make_kwargs(12, saved[:, 3, -4:])
                nfe_before = nfe; prefix = array(kw["y"]["gt"][:, :4]); event_samples = []
                for e in events:
                    t = torch.full((2,), e["t"], dtype=torch.long, device=opt.device)
                    if e["type"] == "undo":
                        np.testing.assert_array_equal(array(latent), trace["undo_input"][e["index"]])
                        latent = diffusion.undo(latent.clone(), latent, est_x_0=None, t=t, debug=False)
                        np.testing.assert_array_equal(array(latent), trace["undo_sample"][e["index"]])
                    else:
                        if label == "native": np.testing.assert_array_equal(array(latent), trace["input"][e["index"]])
                        result = diffusion.ddim_sample(model, latent, t, clip_denoised=False, denoised_fn=None, cond_fn=None, model_kwargs=kw, eta=0)
                        latent = result["sample"]
                        if label == "native":
                            np.testing.assert_array_equal(array(latent), trace["sample"][e["index"]])
                            np.testing.assert_array_equal(array(result["pred_xstart"]), trace["pred_xstart"][e["index"]])
                    event_samples.append(array(latent))
                assert torch.isfinite(latent).all()
                end_rng = rng()
                win4 = array(latent)
                if label == "native":
                    np.testing.assert_array_equal(win4, saved[:, 4])
                    for a, b in zip(end_rng, original_end_rng): assert torch.equal(a, b)
                np.testing.assert_array_equal(prefix, saved[:, 3, -4:])
                branch_nfe = nfe-nfe_before
                nfe_before = nfe
                win5, kw5 = full_window(seed, 15, win4[:, -4:])
                history5 = array(kw5["y"]["gt"][:, :4]); np.testing.assert_array_equal(history5, win4[:, -4:])
                if label == "native": np.testing.assert_array_equal(array(win5), saved[:, 5])
                assert nfe-nfe_before == 27
                outputs.update({label+"_window4": win4, label+"_window5": array(win5), label+"_history4": prefix,
                    label+"_history5": history5, label+"_event_samples": np.stack(event_samples),
                    label+"_end_rng_cpu": array(end_rng[0]), label+"_end_rng_cuda": array(end_rng[1])})
                row["branches"][label] = {"tail_nfe": branch_nfe, "next_window_nfe": 27, "own_history_exact": True, "next_seed": seed+15}
                print(json.dumps({"seed": seed, "branch": label, "tail_nfe": branch_nfe, "elapsed": time.monotonic()-started}), flush=True)
            np.savez_compressed(OUT / f"branches_{seed}.npz", **outputs)
            row["output_sha256"] = c.sha(OUT / f"branches_{seed}.npz"); reports.append(row)
    hook.remove()
    state = torch.load(str(ckpt), map_location="cpu", weights_only=True, mmap=True)["encoder"]
    for name, value in model.state_dict().items(): assert torch.equal(value.cpu(), state[name]), name
    assert all(p.grad is None for p in model.parameters())
    assert nfe == 172 and time.monotonic()-started < p["budget"]["max_seconds"]
    assert torch.cuda.max_memory_allocated()/2**20 < p["budget"]["max_allocated_mib"]
    write("run_report.json", {"status": "PASS", "seconds": time.monotonic()-started, "network_batch_calls": nfe,
        "complete_batch_windows": 6, "partial_batch_windows": 4, "batch_size": 2, "reused_prefix_source_windows": 16,
        "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20, "model_state_unchanged": True, "training_updates": 0, "runs": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("phase", choices=("prepare", "run"))
    globals()[parser.parse_args().phase]()
