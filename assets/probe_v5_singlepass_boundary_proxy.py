"""Zero-gradient test of a fixed t=.5 single-pass boundary proxy.

Uses E-088's train-only frozen closed-loop windows. A pass is not training
admission: the one-pass xt contains GT future, unlike the free ODE path.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import lmdb
import numpy as np
from scipy.stats import spearmanr
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

import probe_v5_independent_train_entry_bound as prior


OUT = prior.BASE / "singlepass_boundary_proxy_v1"
TIME = 0.5


def metrics(value: np.ndarray, mean: np.ndarray, std: np.ndarray) -> dict[str, np.ndarray]:
    rotations = prior.bound.source.matrices(value[..., :141], mean, std)
    velocity = prior.bound.source.velocities(rotations)
    jerk = np.diff(velocity, n=2, axis=1)
    arms = prior.bound.source.ARMS
    entry_speed = np.linalg.norm(velocity[:, 19, arms], axis=-1)
    return {"arm_cross_jerk": np.sqrt(np.mean(np.square(jerk[:, 17:20, arms]), axis=(1, 2, 3))),
            "arm_entry_speed": np.sqrt(np.mean(np.square(entry_speed), axis=1))}


def comparison(proxy: np.ndarray, ode: np.ndarray) -> dict:
    rho = float(spearmanr(proxy, ode).statistic)
    magnitude = float(np.median(np.abs(np.log2((proxy + 1e-6) / (ode + 1e-6)))))
    return {"spearman_rho": rho, "median_abs_log2_ratio": magnitude,
            "proxy_mean": float(np.mean(proxy)), "ode_mean": float(np.mean(ode)),
            "rank_gate": bool(np.isfinite(rho) and rho >= .6),
            "magnitude_gate": bool(np.isfinite(magnitude) and magnitude <= 1.0)}


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(exist_ok=False)

    def save(name: str, data: dict) -> None:
        (OUT / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    protocol = {"status": "FROZEN_BEFORE_E088_OUTPUT_READ", "split": "train",
        "source": "E-088 three independent train chains, four conditioned followups each; original RK4/50 output frozen",
        "singlepass": "One model call at fixed t=0.5. Match E-088 seed per window, reconstruct original Gaussian x1, use train-style straight xt toward GT future, clamp generated known prefix to matched Gaussian bridge, form x0_hat=xt-0.5*v_model.",
        "metrics": ["8-arm cross-boundary SO(3) jerk RMS (indices17:20)",
                    "8-arm first-free-step speed RMS (velocity index19)"],
        "diagnostic_gates_each_metric": {"spearman_rho_at_least": .6,
            "median_absolute_log2_magnitude_ratio_at_most": 1.0},
        "replay_gate": "First conditioned E-088 window raw max abs <=1e-5 and all-joint SO(3) max <=.001deg under same seed; otherwise STOP before proxy metrics.",
        "interpretation": "Even all pass only permits independent-train replication and a separate zero-update gradient safety test; never optimizers, training, or inference default.",
        "limitations": "GT future is inside straight-line xt but not inside ODE trajectory. Twelve windows share three histories, not independent IID observations."}
    save("protocol.json", protocol)
    try:
        source_report = json.loads((prior.OUT / "report.json").read_text())
        selection = json.loads((prior.OUT / "selection.json").read_text())
        if (source_report["status"] != "INDEPENDENT_TRAIN_ROLLOUT_COMPLETE" or
            source_report["current_code_sha256"] != prior.CURRENT_CODE_SHA256 or
            source_report["chains"] != [8000, 12000, 28000] or
            not source_report["model_state_unchanged"] or
            prior.code_fingerprint() != prior.CURRENT_CODE_SHA256):
            raise RuntimeError("E-088/current-source binding changed")
        archive = np.load(prior.OUT / "pure_rollout.npz", allow_pickle=False)
        ode, gt = archive["prediction"], archive["target"]
        if ode.shape != (5, 3, 34, 192) or gt.shape != (5, 3, 34, 192):
            raise RuntimeError("E-088 shape changed")
        if not np.array_equal(ode[1:, :, :20], ode[:-1, :, 10:30]):
            raise RuntimeError("E-088 generated prefix contract changed")

        checkpoint = prior.ROOT / "checkpoints/beat" / prior.PILOT / "model/ckpt_e004.tar"
        if prior.file_hash(checkpoint) != source_report["checkpoint_sha256"]:
            raise RuntimeError("E4 checkpoint changed")
        source = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config, weights = source["config"], source["encoder"]
        del source
        gc.collect()
        prior.validate_training_logic_checkpoint(config)
        opt = SimpleNamespace(**config)
        opt.device, opt.mode, opt.is_train, opt.resume = torch.device("cuda:0"), "test", False, False
        cache_root = prior.ROOT / "data/BEAT/beat_cache" / prior.CACHE / "train"
        opt.mean_pose_path = str(cache_root) + "/"
        opt.train_data_path = opt.mean_pose_path
        opt.new_cache = opt.rebuild_motion_cache = False
        if prior.validate_axis_angle_stats(cache_root) != config["axis_angle_stats_id"]:
            raise RuntimeError("Axis-angle statistics changed")
        environment = lmdb.open(str(cache_root / "bvh_rot_cache_len34_stride10"),
                                readonly=True, lock=False, readahead=False)
        try:
            with environment.begin(write=False) as transaction:
                chains = [{"start": item["start"], "indices": item["indices"],
                           "rows": [prior.sample_from_lmdb(transaction, index) for index in item["indices"]]}
                          for item in selection["chains"]]
        finally:
            environment.close()
        if [chain["start"] for chain in chains] != [8000, 12000, 28000]:
            raise RuntimeError("Train selection changed")
        hubert_root = cache_root / "aud_feat_cache/hubert_large_ls960_ft"
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(2468)
        model = prior.UniDiffuser(opt=opt, input_feats=opt.net_dim_pose, audio_dim=opt.audio_dim,
            aud_latent_dim=opt.audio_latent_dim, style_dim=opt.style_dim, num_frames=opt.n_poses,
            num_layers=opt.num_layers, latent_dim=opt.latent_dim, no_clip=opt.no_clip,
            no_eff=opt.no_eff, pe_type=opt.PE)
        model.load_state_dict(weights, strict=True)
        del weights
        model = model.to(opt.device).eval()
        original_hash = prior.state_hash(model)
        if original_hash != json.loads((prior.BASE / "physical_prefix_intervention_v5/report.json").read_text())["model_state_sha256_before"]:
            raise RuntimeError("Model state changed")
        sampler = prior.FlowMatching(opt)
        mean = np.load(cache_root / "axis_angle_mean.npy")
        std = np.maximum(np.load(cache_root / "axis_angle_std.npy"), .01)
        all_proxy, all_ode = [], []
        replay_max_raw = 0.0
        replay_max_so3 = 0.0
        for offset in range(1, 5):
            audio, target, speaker, add_cond = prior.batch(chains, offset, hubert_root, opt.device)
            previous = torch.from_numpy(ode[offset - 1]).to(opt.device)
            condition = prior.rolling_condition(target, previous)
            kwargs = {"audio_emb": audio, "person_id": speaker,
                "length": torch.full((3,), 34, device=opt.device, dtype=torch.long),
                "add_cond": add_cond, "pe_type": opt.PE, "y": condition}
            if offset == 1:
                torch.manual_seed(700000 + offset)
                replay = sampler.sample_with_inpaint(model, target.shape, kwargs,
                    condition, progress=False, device=opt.device).cpu().numpy()
                replay_max_raw = float(np.max(np.abs(replay - ode[offset])))
                archived_rot = prior.bound.source.matrices(ode[offset, ..., :141], mean, std)
                replay_rot = prior.bound.source.matrices(replay[..., :141], mean, std)
                replay_max_so3 = float(prior.bound.distance_deg(archived_rot, replay_rot).max())
                if replay_max_raw > 1e-5 or replay_max_so3 > .001:
                    raise RuntimeError(f"Paired E-088 replay drift: raw={replay_max_raw}, SO3={replay_max_so3}")
            torch.manual_seed(700000 + offset)
            initial_noise = torch.randn(*target.shape, device=opt.device)
            known_noise = torch.randn_like(condition["gt"])
            xt = .5 * target + .5 * initial_noise
            xt = torch.where(condition["outpainting_mask"],
                .5 * condition["gt"] + .5 * known_noise, xt)
            with torch.no_grad():
                velocity = model(xt, timesteps=torch.full((3,), 500., device=opt.device), **kwargs)
                estimate = xt - TIME * velocity
                anchored = torch.where(condition["outpainting_mask"], condition["gt"], estimate)
            if not torch.isfinite(anchored).all():
                raise RuntimeError("Nonfinite one-pass output")
            all_proxy.append(anchored.cpu().numpy())
            all_ode.append(ode[offset])
        if prior.state_hash(model) != original_hash:
            raise RuntimeError("Model state changed during zero-gradient probe")
        proxy = np.concatenate(all_proxy)
        ode_rows = np.concatenate(all_ode)
        proxy_metric, ode_metric = metrics(proxy, mean, std), metrics(ode_rows, mean, std)
        comparisons = {key: comparison(proxy_metric[key], ode_metric[key])
                       for key in proxy_metric}
        gates = {key: values["rank_gate"] and values["magnitude_gate"]
                 for key, values in comparisons.items()}
        report = {"status": "ZERO_GRADIENT_PROXY_DIAGNOSTIC", "source_e088": str(prior.OUT),
            "checkpoint_sha256": source_report["checkpoint_sha256"],
            "current_code_sha256": prior.CURRENT_CODE_SHA256,
            "replay_max_raw": replay_max_raw, "replay_max_so3_deg": replay_max_so3,
            "model_state_unchanged": True, "windows": 12,
            "comparisons": comparisons, "diagnostic_gates": gates,
            "all_diagnostic_gates_pass": all(gates.values()),
            "per_window": [{"index": i, **{key + "_proxy": float(proxy_metric[key][i])
                for key in proxy_metric}, **{key + "_ode": float(ode_metric[key][i])
                for key in ode_metric}} for i in range(12)],
            "scope": "Train-only fixed E4 inference and one forward at t=.5, no gradient/optimizer/validation. GT future enters straight xt, so correlation is not evidence of an inference-path surrogate or quality benefit.",
            "elapsed_seconds": time.perf_counter() - started}
        save("report.json", report)
        print(json.dumps({"status": report["status"], "replay_raw": replay_max_raw,
            "comparisons": comparisons, "gates": gates, "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)
    except Exception as error:
        save("stop.json", {"status": "STOP", "error": repr(error),
                           "elapsed_seconds": time.perf_counter() - started})
        raise


if __name__ == "__main__":
    main()
