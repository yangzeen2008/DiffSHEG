"""Bounded public-demo inference through frozen upstream DiffSHEG core.

One 94-frame / 6.267-second Scott clip, two seeds and one replay per audio
recipe. No dataset loader, optimizer, smoothing, or server is used.
"""
import ast
import gc
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "archives/downloads/official_diffsheg"
SOURCE = BASE / "source"
OUT = ROOT / "bvh_output/official_diffsheg/baseline_v1"
sys.path.insert(0, str(SOURCE))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from models import UniDiffuser
from models.gaussian_diffusion import get_named_beta_schedule, ModelMeanType, ModelVarType, LossType
from models.respace import SpacedDiffusion, space_timesteps
from options.train_options import TrainCompOptions


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def upstream_functions():
    tree = ast.parse((SOURCE / "trainers/ddpm_beat_trainer.py").read_text())
    trainer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DDPMTrainer_beat")
    custom = next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == "test_custom_aud")
    wanted = [next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_hubert_from_16k_speech_long"),
              next(n for n in trainer.body if isinstance(n, ast.FunctionDef) and n.name == "generate_batch"),
              next(n for n in custom.body if isinstance(n, ast.FunctionDef) and n.name == "get_windows")]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(SOURCE / "trainers/ddpm_beat_trainer.py"), "exec"), scope)
    return scope


def main():
    started = time.monotonic()
    if (OUT / "run_summary.json").exists():
        raise RuntimeError("Completed run exists; preserve it")
    manifest = json.loads((OUT / "preparation_manifest.json").read_text())
    for name, digest in manifest["source_files"].items():
        assert sha(SOURCE / name) == digest, name
    for name, digest in manifest["stats_files"].items():
        assert sha(BASE / "stats" / name) == digest, name
    checkpoint = BASE / "fgd_best.tar"
    assert checkpoint.stat().st_size == manifest["checkpoint_member"]["uncompressed_bytes"]
    checksum = 0
    with checkpoint.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            checksum = zlib.crc32(chunk, checksum)
    assert f"{checksum:08x}" == manifest["checkpoint_member"]["zip_crc32"]
    checkpoint_hash = sha(checkpoint)
    audio = ROOT / "audios/2_scott_0_3_3.wav"
    blob = subprocess.check_output(["git", "hash-object", str(audio)], cwd=ROOT).decode().strip()
    assert blob == "9bfe2a318929949b5ac4c8d88b0863225ed95589"
    parser = TrainCompOptions()
    parser.initialize()
    opt = parser.parser.parse_args(["--dataset_name", "beat", "--n_poses", "34", "--ddim", "--timestep_respacing", "ddim25",
        "--overlap_len", "4", "--mode", "test_custom_audio", "--jump_n_sample", "2", "--ckpt", "fgd_best.tar"])
    opt.device = torch.device("cuda:0")
    opt.is_train = False
    # Values set by upstream runner.main_worker for BEAT.
    opt.net_dim_pose, opt.split_pos, opt.dim_pose, opt.expression_dim = 192, 141, 141, 51
    opt.audio_dim, opt.style_dim, opt.speaker_dim = 128, 30, 30
    opt.fps, opt.pose_fps = 15, 15
    opt.word_f, opt.emotion_f = 128, 8
    protocol = {"kind": "public_demo_bounded_smoke_not_quality_benchmark", "upstream_revision": manifest["upstream_revision"],
        "checkpoint_sha256": checkpoint_hash, "checkpoint_crc32": f"{checksum:08x}", "audio_sha256": sha(audio),
        "audio_git_blob": blob, "audio_source": str(audio.relative_to(ROOT)), "start_seconds": 0,
        "frames": 94, "fps": 15, "window_starts": [0, 30, 60], "window_size": 34, "overlap": 4,
        "seeds": [1234, 5678], "replay_seed": 1234, "speaker_id_one_based": 2,
        "arms": ["official_custom_audio_22050_declared16000", "rate_corrected_16000"],
        "sampler": "unmodified upstream DDIM25/FOPPAS, jump_length3, jump_n_sample2, addBlendTrue",
        "commit_rule": "intermediate windows emit first30; final emits34; no duplicate or dropped physical frames",
        "postprocessing": "none beyond native FOPPAS overlap blend and official denormalization",
        "budget": {"max_generated_windows": 18, "max_run_seconds": 600, "training_updates": 0},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__, "librosa": librosa.__version__, "gpu": torch.cuda.get_device_name(0)},
        "compatibility": "HuBERT legacy weight_norm key mapping; CPU transport into Wav2Vec2Processor; eval mode; PyTorch2.1 rather than README1.13.1",
        "harness_sha256": sha(__file__), "hubert_compat_sha256": sha(ROOT / "utils/hubert.py"),
        "options": {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(opt).items()}}
    save("protocol.json", protocol)
    print("PROTOCOL_FROZEN", flush=True)
    # Restricted tensor/primitive deserialization only, never default pickle.
    state = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
    model = UniDiffuser(opt=opt, input_feats=192, audio_dim=128, aud_latent_dim=opt.audio_latent_dim,
        style_dim=30, num_frames=34, num_layers=opt.num_layers, latent_dim=opt.latent_dim,
        no_clip=opt.no_clip, no_eff=opt.no_eff, pe_type=opt.PE)
    # The public release retains an unused projection from an older constructor.
    # Upstream load(strict=False) ignores it. Allow only these exact six extras,
    # and require every tensor in the published inference graph to match.
    unused = {f"encoder_aud.feat_proj.{layer}.{kind}" for layer in (0, 1, 3) for kind in ("weight", "bias")}
    assert set(state["encoder"]) - set(model.state_dict()) == unused
    assert not (set(model.state_dict()) - set(state["encoder"]))
    extra_info = {k: {"shape": list(state["encoder"][k].shape),
        "sha256": hashlib.sha256(state["encoder"][k].numpy().tobytes()).hexdigest()} for k in sorted(unused)}
    assert not hasattr(model.encoder_aud, "feat_proj")
    match = model.load_state_dict({k: v for k, v in state["encoder"].items() if k not in unused}, strict=True)
    identity = {"checkpoint_sha256": checkpoint_hash, "epoch": state["ep"], "total_it": state["total_it"],
        "strict_load": str(match), "parameter_count": sum(p.numel() for p in model.parameters()),
        "tensor_keys": len(state["encoder"]), "safe_weights_only_load": True,
        "unused_release_keys": extra_info, "active_graph_missing_keys": 0,
        "load_note": "Same ignored keys as upstream strict=False; active graph loaded strictly"}
    del state
    gc.collect()
    print(json.dumps(identity), flush=True)
    save("checkpoint_identity.json", identity)
    # Existing local compatibility helper restores exactly the cached pretrained
    # positional-convolution tensors when new Torch key names differ.
    spec = importlib.util.spec_from_file_location("official_hubert_compat", ROOT / "utils/hubert.py")
    compat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compat)
    processor, hubert = compat.load_hubert_components(device=opt.device)
    hf = Path.home() / ".cache/huggingface/hub/models--facebook--hubert-large-ls960-ft/snapshots/ece5fabbf034c1073acae96d5401b25be96709d8"
    feature_identity = {"snapshot": hf.name, "files_sha256": {p.name: sha(p) for p in hf.iterdir() if p.is_file()}}
    scope = upstream_functions()
    features = {}
    for arm in protocol["arms"]:
        rate = 22050 if arm.startswith("official") else 16000
        wave, sr = librosa.load(str(audio), sr=rate, duration=94/15)
        mel_audio = librosa.resample(wave, orig_sr=sr, target_sr=18000)
        mel = librosa.feature.melspectrogram(y=mel_audio, sr=18000, hop_length=1200, n_mels=128)[..., :-1].T
        assert mel.shape == (94, 128), mel.shape
        with torch.no_grad():
            pre = scope["get_hubert_from_16k_speech_long"](hubert, processor, torch.from_numpy(wave).unsqueeze(0), device=opt.device)
            pre = F.interpolate(pre.swapaxes(-1, -2).unsqueeze(0), size=94, mode="linear", align_corners=True).swapaxes(-1, -2)
        features[arm] = {"mel": torch.from_numpy(mel).unsqueeze(0).to(opt.device), "hubert": pre.to(opt.device)}
        np.savez_compressed(OUT / f"features_{arm}.npz", mel=mel, hubert=pre.numpy(), input_wave=wave, sample_rate=sr)
        feature_identity[arm] = {"actual_sample_rate": sr, "declared_hubert_rate": 16000, "wave_samples": len(wave),
            "mel_frames": len(mel), "hubert_frames_interpolated": int(pre.shape[1])}
    sf.write(OUT / "demo_audio.wav", librosa.load(str(audio), sr=16000, duration=94/15)[0], 16000, subtype="PCM_16")
    save("feature_identity.json", feature_identity)
    del hubert, processor
    gc.collect()
    torch.cuda.empty_cache()
    model = model.to(opt.device).eval().requires_grad_(False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    diffusion = SpacedDiffusion(use_timesteps=space_timesteps(1000, "ddim25"), opt=opt,
        betas=get_named_beta_schedule("linear", 1000), model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.FIXED_SMALL, loss_type=LossType.MSE, rescale_timesteps=False)
    runner = types.SimpleNamespace(opt=opt, device=opt.device, encoder=model, diffusion_ddim_val=diffusion)
    runner.generate_batch = types.MethodType(scope["generate_batch"], runner)
    calls = []
    hook = model.register_forward_pre_hook(lambda module, args: calls.append(int(args[1][0])))
    person = F.one_hot(torch.tensor([1], device=opt.device), 30).float()
    stats = BASE / "stats/data/BEAT/beat_cache/beat_4english_15_141/train"
    aa_mean, aa_std = np.load(stats / "axis_angle_mean.npy"), np.load(stats / "axis_angle_std.npy")
    face_mean, face_std = np.load(stats / "facial52/json_mean.npy"), np.load(stats / "facial52/json_std.npy")
    runs = []
    saved = {}
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for arm in protocol["arms"]:
            for run_i, seed in enumerate([1234, 5678, 1234]):
                assert time.monotonic() - started < 600, "Run budget exceeded"
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                arrays, commits, history_checks, nfes, step_times = [], [], [], [], []
                mel_windows = scope["get_windows"](features[arm]["mel"], 34, 30)
                cond_windows = scope["get_windows"]({"pretrain_aud_feat": features[arm]["hubert"]}, 34, 30)
                t0 = time.monotonic()
                for i, (mel, cond) in enumerate(zip(mel_windows, cond_windows)):
                    known = torch.zeros((1, 34, 192), device=opt.device)
                    mask = torch.zeros_like(known, dtype=torch.bool)
                    if i:
                        known[:, :4] = previous[:, -4:]
                        mask[:, :4] = True
                        assert torch.equal(known[:, :4], previous[:, -4:])
                    before = len(calls)
                    output = runner.generate_batch(mel, person, 192, cond, {"gt": known, "outpainting_mask": mask})
                    assert torch.isfinite(output).all()
                    history_checks.append({"window": i, "history_source_exact": True,
                        "overlap_revision_rms": float((output[:, :4] - known[:, :4]).square().mean().sqrt()) if i else None})
                    nfes.append(len(calls) - before)
                    step_times.append(calls[before:])
                    arr = output.cpu().numpy()[0]
                    arrays.append(arr)
                    commits.append(arr if i == 2 else arr[:30])
                    previous = output
                torch.cuda.synchronize()
                joined = np.concatenate(commits)
                assert joined.shape == (94, 192)
                stem = f"{arm}_seed{seed}" + ("_replay" if run_i == 2 else "")
                np.savez_compressed(OUT / f"{stem}.npz", windows=np.array(arrays), joined=joined,
                    axis_angle=joined[:, :141]*aa_std + aa_mean, expression=joined[:, 141:]*face_std + face_mean)
                replay = bool(np.array_equal(joined, saved[arm])) if run_i == 2 else None
                if run_i == 0:
                    saved[arm] = joined.copy()
                if run_i == 2:
                    assert replay, "Replay differs"
                runs.append({"arm": arm, "seed": seed, "replay": run_i == 2, "replay_equal": replay,
                    "seconds": time.monotonic() - t0, "nfe_per_window": nfes, "diffusion_timesteps": step_times,
                    "history": history_checks, "output_sha256": sha(OUT / f"{stem}.npz")})
                print(json.dumps({k: v for k, v in runs[-1].items() if k not in ("diffusion_timesteps", "history")}), flush=True)
    hook.remove()
    assert sha(checkpoint) == checkpoint_hash
    save("run_summary.json", {"status": "SMOKE_PASS_NOT_QUALITY_ACCEPTANCE", "runs": runs,
        "windows": 18, "total_network_evaluations": sum(sum(r["nfe_per_window"]) for r in runs),
        "peak_inference_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
        "total_seconds": time.monotonic()-started, "checkpoint_unchanged": True, "training_updates": 0})
    print("SMOKE_PASS_NOT_QUALITY_ACCEPTANCE", flush=True)


if __name__ == "__main__":
    main()
