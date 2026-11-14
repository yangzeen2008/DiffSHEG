"""Bounded fresh-model memorization and paired teacher/rolling-history benchmark.

Train split only. Production FM/model/trainer method bodies are used unchanged;
the trainer methods are AST-loaded to avoid unrelated raw-audio initialization.
No production checkpoint or inference defaults are changed.
"""
from __future__ import annotations

import argparse
import ast
from collections import OrderedDict
import hashlib
from importlib.machinery import ModuleSpec
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
import types

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Only the pure rotation/layout submodules are needed, not BeatDataset/raw audio.
light = types.ModuleType("datasets")
light.__path__ = [str(ROOT / "datasets")]
light.__spec__ = ModuleSpec("datasets", loader=None, is_package=True)
sys.modules["datasets"] = light

import lmdb
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
from datasets import rotation_converter as rot_cvt
from datasets.beat_bvh_layout import CANONICAL_SPINE_NECK_141_JOINTS
from models.flow_matching import FlowMatching
from models.transformer import UniDiffuser
from utils.prefix_conditioning import (anchor_known_prefix, future_derivative_mask,
    known_frame_mask, prediction_frame_mask, normalize_prefix_condition,
    make_training_prefix_condition)
from utils.temporal_training import (ARM_CHAIN_NAMES, expression_temporal_errors,
    gesture_joint_names, temporal_frame_weights, temporal_joint_weights,
    topk_temporal_tail_loss, weighted_vector_mse, validate_auxiliary_options)
from utils.training_safety import weighted_prediction_mse
from utils.rotation_contract import validate_axis_angle_stats, validate_training_logic_checkpoint
from utils.window_stitching import audio_windows_are_consecutive

BASE = ROOT / "bvh_output/root_motion_validation/principal_v5_temporalA"
OUT = BASE / "memorization_benchmark_v2"
CACHE = ROOT / "data/BEAT/beat_cache/beat_4english_15_141_sync_v3_principal_v4/train"
CONFIG = ROOT / "checkpoints/beat/beat_FM_aa_principal_v5_temporalA_local_pilot_v1/local_config.json"
TRAINER = ROOT / "trainers/ddpm_beat_trainer.py"
WINDOWS = 8
TRAIN_BASES = (16000, 24000)
HOLDOUT_BASES = (18000, 34000)
MILESTONES = (0, 128, 512, 1024, 2048)
SEEDS = (19391, 27449)
MAX_SECONDS = 1800
METHODS = {"forward", "backward_G", "_gesture_rotation_matrices", "_gesture_angular_kinematics",
    "_linear_kinematics", "_mean_feature_loss", "_masked_batch_mean",
    "_weighted_gesture_temporal_loss", "_joint_expression_temporal_loss", "_reduce_temporal_loss"}
ARMS = [i for i, name in enumerate(CANONICAL_SPINE_NECK_141_JOINTS) if name in ARM_CHAIN_NAMES]
FINGERS = [i for i, name in enumerate(CANONICAL_SPINE_NECK_141_JOINTS)
           if name.startswith(("RHand", "LHand")) and name not in ("RHand", "LHand")]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_hashes():
    files = [p for sub in ("models", "trainers", "datasets", "utils", "options")
             for p in sorted((ROOT / sub).rglob("*.py"))]
    files += [Path(__file__), CONFIG]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def state_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def trainer_class():
    tree = ast.parse(TRAINER.read_text(encoding="utf-8"), filename=str(TRAINER))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DDPMTrainer_beat")
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert {n.name for n in methods} == METHODS
    unit = ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(name="BoundTrainer", bases=[],
        keywords=[], body=methods, decorator_list=[])], type_ignores=[]))
    namespace = dict(globals())
    exec(compile(unit, str(TRAINER), "exec"), namespace)
    return namespace["BoundTrainer"]


def condition(target, previous=None):
    context = torch.zeros_like(target)
    context[:, :20] = target[:, :20] if previous is None else previous[:, 10:30].detach()
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[:, :20] = True
    return {"gt": context, "outpainting_mask": mask}


def prepare():
    OUT.mkdir(exist_ok=False)
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    validate_training_logic_checkpoint(config)
    manifest_path = CACHE / "bvh_rot_cache_len34_stride10/motion_manifest.json"
    hubert_path = CACHE / "aud_feat_cache/hubert_large_ls960_ft"
    manifest = json.loads(manifest_path.read_text())
    hm = json.loads((hubert_path / "manifest.json").read_text())
    assert manifest["cache_id"] == config["motion_cache_ids"]["train"] == hm["source_motion_cache_id"]
    assert manifest["sample_count"] == hm["sample_count"] == 38468
    assert validate_axis_angle_stats(CACHE) == config["axis_angle_stats_id"]
    assert (config["n_poses"], config["fm_prefix_frames"], config["fm_future_lookahead_frames"]) == (34, 20, 4)
    assert (config["fm_solver"], config["fm_sample_steps"], config["lr"]) == ("rk4", 50, .0002)
    assert config.get("diversity_loss_weight", 0) == 0
    old = json.loads((BASE / "gesture_only_low_lr_screen/protocol.json").read_text())
    used = set(old["original_train_indices"] + old["additional_unique_train_indices"])
    # Exclude known prior diagnostic neighborhoods; select by index/continuity,
    # never by output smoothness or ease of memorization.
    for start in (0, 300, 1000, 3100, 5000, 8000, 10000, 11000, 12000, 15000,
                  18000, 20000, 22100, 25000, 28000, 29000, 30000, 32000, 36000):
        used.update(range(max(0, start-3), start+60))
    arrays, selection = {}, {}
    env = lmdb.open(str(CACHE / "bvh_rot_cache_len34_stride10"), readonly=True, lock=False, readahead=False)
    with env.begin() as tx:
        def row(index):
            blob = tx.get(f"{index:05d}".encode())
            if blob is None:
                raise RuntimeError(f"Missing train row {index}")
            return pickle.loads(blob)
        for label, bases in (("seen", TRAIN_BASES), ("heldout_train", HOLDOUT_BASES)):
            selection[label] = []
            for ci, base in enumerate(bases):
                for start in range(base, base+401):
                    indices = list(range(start, start+WINDOWS))
                    # Three extra windows prevent partial physical overlap with
                    # earlier diagnostic examples or the other selected chains.
                    if set(range(start-3, start+WINDOWS+3)) & used:
                        continue
                    rows = [row(i) for i in indices]
                    valid = all(np.array_equal(a[8], b[8])
                        and np.allclose(a[1][10:], b[1][:24], atol=1e-5, rtol=0)
                        and np.allclose(a[4][10:], b[4][:24], atol=1e-5, rtol=0)
                        and audio_windows_are_consecutive(torch.from_numpy(a[2]), torch.from_numpy(b[2]),
                            pose_stride=10, pose_fps=15, audio_fps=16000)
                        for a,b in zip(rows, rows[1:]))
                    if valid:
                        break
                else:
                    raise RuntimeError(f"No eligible continuous chain near {base}")
                used.update(range(start-3, start+WINDOWS+3))
                selection[label].append({"start":start, "indices":indices, "speaker":np.asarray(rows[0][8]).tolist()})
                for offset, (index, r) in enumerate(zip(indices, rows)):
                    key = f"{label}_{ci}_{offset}"
                    arrays[key+"_motion"] = np.concatenate((r[1], r[4]), axis=-1).astype(np.float32)
                    arrays[key+"_mel"] = np.asarray(r[3], dtype=np.float32)
                    arrays[key+"_speaker"] = np.asarray(r[8])
                    arrays[key+"_sem"] = np.asarray(r[7], dtype=np.float32)
                    arrays[key+"_audio"] = np.asarray(r[2], dtype=np.float32)
                    raw = torch.from_numpy(np.load(hubert_path/f"{index:05d}.npy").copy()).float()
                    arrays[key+"_hubert"] = F.interpolate(raw.T.unsqueeze(0), size=34,
                        mode="linear", align_corners=True).squeeze(0).T.numpy()
    env.close()
    for key, filename in (("aa_mean", "axis_angle_mean.npy"), ("aa_std", "axis_angle_std.npy"),
                          ("face_std", "facial52/json_std.npy")):
        arrays[key] = np.load(CACHE/filename)
    np.savez_compressed(OUT/"data.npz", **arrays)
    protocol = {"status":"FROZEN_BEFORE_MODEL_OR_UPDATES", "user_authorized":True,
        "question":"Can fresh current v5 memorize 16 seen train windows, then retain quality under self history?",
        "initialization":"fresh full UniDiffuser seed 602925; no old weights or Adam loaded",
        "training":"exact current formal loss; full model; Adam lr 0.0002, betas .9/.999, eps1e-8; clip0.5; batch8",
        "condition":"100% exact GT 20-frame prefix, no prefix noise; deliberately easier capacity benchmark",
        "epochs_note":"Update-limited repetition of 16 windows, NOT 500/full-data epochs or pilot promotion",
        "max_updates":2048, "max_total_seconds":MAX_SECONDS, "evaluation_milestones":MILESTONES,
        "sampling_seeds":SEEDS, "solver":"RK4/50", "postprocessing":False,
        "rolling":"Every chain starts with the same GT20 anchor; later windows use their own previous [10:30]. No no-prefix-start claim.",
        "quality_gate_per_chain_seed":{"arm_pose_rms_deg_max":10, "finger_pose_rms_deg_max":15,
            "arm_jerk_to_gt_max":1.5, "arm_speed_to_gt_range":[.8,1.2],
            "arm_excursion_ratio_min_if_gt_over_3deg":.8, "face_rmse_max":.05},
        "stop":"Nonfinite loss/gradient/output, state or binding failure, CUDA allocated peak>8GiB; time cap; no automatic retry or retuning.",
        "early_success":"Both modes pass all four seen chain/seed cases at two consecutive milestones, then final held-out-train check only.",
        "heldout":"Two new train chains reserved until final model; not official validation and not a test of population generalization.",
        "selection":selection, "cache_id":manifest["cache_id"], "stats_id":config["axis_angle_stats_id"],
        "data_sha256":digest(OUT/"data.npz"), "source_hashes":source_hashes(),
        "limitations":"One fresh initialization. Failure without convergence is inconclusive. Memorization does not establish production quality or multimodal diversity."}
    save_json("protocol.json", protocol)
    save_json("config.json", config)
    save_json("status.json", {"stage":"PREPARED", "selection":selection})
    print(json.dumps({"prepared":True, "selection":selection}), flush=True)


def rotations(values, bank):
    aa = values[..., :141]*np.maximum(bank["aa_std"], .01)+bank["aa_mean"]
    return Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(*values.shape[:-1],47,3,3)


def velocity(r):
    rel = r[..., :-1,:,:,:].swapaxes(-1,-2) @ r[..., 1:,:,:,:]
    return np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec()).reshape(*rel.shape[:-2],3)


def score(pred, gt, bank):
    """Input [windows,34,192]; score only ten new frames per window."""
    p, g = rotations(pred,bank), rotations(gt,bank)
    def rms(x): return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))
    error = Rotation.from_matrix((g[:,20:30].swapaxes(-1,-2)@p[:,20:30]).reshape(-1,3,3)).magnitude()
    error = np.rad2deg(error).reshape(len(p),10,47)
    pv, gv = velocity(p[:,20:30]), velocity(g[:,20:30])
    pj, gj = np.diff(pv,n=2,axis=1), np.diff(gv,n=2,axis=1)
    # Within-window excursion is reported separately from speed and long-chain drift.
    def excursion(r):
        rel = r[:,20:21].swapaxes(-1,-2) @ r[:,20:30]
        a = Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude().reshape(len(r),10,47)
        return rms(np.rad2deg(a[...,ARMS]))
    pe, ge = excursion(p), excursion(g)
    face = (pred[:,20:30,141:]-gt[:,20:30,141:])*bank["face_std"]
    row = {"rotation_mse_rad2":float(np.mean(np.deg2rad(error)**2)),
        "arm_pose_rms_deg":rms(error[...,ARMS]), "finger_pose_rms_deg":rms(error[...,FINGERS]),
        "arm_jerk":rms(pj[...,ARMS,:]), "gt_arm_jerk":rms(gj[...,ARMS,:]),
        "arm_jerk_ratio":rms(pj[...,ARMS,:])/max(rms(gj[...,ARMS,:]),1e-8),
        "arm_speed":rms(pv[...,ARMS,:]), "gt_arm_speed":rms(gv[...,ARMS,:]),
        "arm_speed_ratio":rms(pv[...,ARMS,:])/max(rms(gv[...,ARMS,:]),1e-8),
        "arm_excursion_deg":pe, "gt_arm_excursion_deg":ge, "arm_excursion_ratio":pe/max(ge,1e-8),
        "face_rmse":rms(face)}
    # Boundary stencil covers positions 17..19, including the first free frame.
    pjall, gjall = np.diff(velocity(p),n=2,axis=1), np.diff(velocity(g),n=2,axis=1)
    row["boundary_arm_jerk"] = rms(pjall[:,17:20,ARMS,:])
    row["gt_boundary_arm_jerk"] = rms(gjall[:,17:20,ARMS,:])
    row["pass"] = bool(row["arm_pose_rms_deg"]<=10 and row["finger_pose_rms_deg"]<=15
        and row["arm_jerk_ratio"]<=1.5 and .8<=row["arm_speed_ratio"]<=1.2
        and (ge<=3 or row["arm_excursion_ratio"]>=.8) and row["face_rmse"]<=.05)
    return row


def main_run(smoke=False):
    started = time.perf_counter()
    protocol = json.loads((OUT/"protocol.json").read_text(encoding="utf-8"))
    assert source_hashes() == protocol["source_hashes"]
    assert digest(OUT/"data.npz") == protocol["data_sha256"]
    flag = OUT/("smoke_started.json" if smoke else "run_started.json")
    with flag.open("x", encoding="utf-8") as f:
        json.dump({"started_local":time.strftime("%Y-%m-%d %H:%M:%S")},f)
    if not smoke:
        assert json.loads((OUT/"smoke.json").read_text())["passed"]
    def status(stage, **extra):
        row = {"stage":stage, "elapsed_seconds":time.perf_counter()-started, **extra}
        save_json("status.json", row)
        print(json.dumps(row),flush=True)
    status("LOADING", smoke=smoke)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available()
    free,total = torch.cuda.mem_get_info()
    if free < 8*2**30: raise RuntimeError("Need 8GiB free CUDA memory; do not compete with other work")
    opt = types.SimpleNamespace(**json.loads((OUT/"config.json").read_text()))
    opt.device, opt.is_train, opt.mode, opt.resume = torch.device("cuda:0"), True, "train", False
    opt.mean_pose_path = str(CACHE)+"/"
    opt.batch_size, opt.grad_accum_steps, opt.gradient_diagnostics_every = 8,1,0
    opt.fm_prefix_unconditional_prob, opt.fm_prefix_context_noise_std = 0.,0.
    opt.fm_transition_blend, opt.fm_rotation_speed_limit_deg, opt.fm_rotation_smoothing_strength = 0,0.,0.
    validate_auxiliary_options(opt)
    torch.manual_seed(602925)
    model = UniDiffuser(opt=opt,input_feats=opt.net_dim_pose,audio_dim=opt.audio_dim,
        aud_latent_dim=opt.audio_latent_dim,style_dim=opt.style_dim,num_frames=opt.n_poses,
        num_layers=opt.num_layers,latent_dim=opt.latent_dim,no_clip=opt.no_clip,
        no_eff=opt.no_eff,pe_type=opt.PE).to(opt.device)
    initial = state_hash(model)
    bank = dict(np.load(OUT/"data.npz", allow_pickle=False))
    trainer = trainer_class()()
    trainer.opt, trainer.device, trainer.epoch = opt,opt.device,0
    trainer.encoder,trainer.diffusion = model,FlowMatching(opt)
    trainer.axis_angle_mean = torch.from_numpy(bank["aa_mean"]).float()
    trainer.axis_angle_std = torch.from_numpy(bank["aa_std"]).float().clamp_min(.01)
    trainer.face_std = bank["face_std"]
    trainer.mse_criterion = torch.nn.MSELoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=.0002)
    torch.cuda.reset_peak_memory_stats()
    def batch(label, ids):
        keys = [f"{label}_{idx//WINDOWS}_{idx%WINDOWS}" for idx in ids]
        def stack(field):
            return torch.from_numpy(np.stack([bank[k+"_"+field] for k in keys])).float().to(opt.device)
        person = F.one_hot(stack("speaker").long().reshape(-1), num_classes=30).float()
        return [stack("mel"),stack("motion"),person], {"pretrain_aud_feat":stack("hubert")}, stack("sem")
    def check_budget():
        if torch.cuda.max_memory_allocated() > 8*2**30:
            raise RuntimeError("8GiB allocated-memory cap exceeded")
        if time.perf_counter()-started > MAX_SECONDS:
            raise TimeoutError("Total wall-clock cap reached")
    def losses(data, cond, sem, seed, training):
        torch.manual_seed(seed)
        model.train(training)
        trainer.in_sem = sem
        trainer.forward(data, add_cond=cond, inpaint_dict=condition(data[1]))
        logs = trainer.backward_G()
        if not all(math.isfinite(v) for v in logs.values()):
            raise RuntimeError("Nonfinite loss")
        return logs
    @torch.no_grad()
    def fixed_probe():
        result = []
        for si,ids in enumerate((list(range(8)), list(range(8,16)))):
            data,cond,sem = batch("seen",ids)
            for seed in (49157,65537):
                result.append(losses(data,cond,sem,seed+si,False))
        return {k:float(np.mean([r[k] for r in result])) for k in result[0]}
    @torch.no_grad()
    def evaluate(step,label="seen"):
        model.eval()
        rows, arrays = [], {}
        for seed in SEEDS:
            for mode in ("teacher", "rolling"):
                previous = None
                preds,targets = [],[]
                for offset in range(WINDOWS):
                    check_budget()
                    data,cond,_ = batch(label,[offset,WINDOWS+offset])
                    prefix = condition(data[1], previous if mode=="rolling" else None)
                    torch.manual_seed(seed+offset*100003)
                    kwargs = {"audio_emb":data[0], "person_id":data[2],
                        "length":torch.full((2,),34,device=opt.device,dtype=torch.long),
                        "add_cond":cond, "pe_type":opt.PE, "y":prefix}
                    pred = trainer.diffusion.sample_with_inpaint(model, data[1].shape,kwargs,prefix,
                        progress=False,device=opt.device)
                    if not torch.isfinite(pred).all(): raise RuntimeError("Nonfinite pure output")
                    torch.testing.assert_close(pred[:,:20],prefix["gt"][:,:20],rtol=0,atol=0)
                    previous = pred
                    preds.append(pred.cpu().numpy()); targets.append(data[1].cpu().numpy())
                p,g = np.stack(preds),np.stack(targets)
                arrays[f"{mode}_{seed}"] = p
                arrays["target"] = g
                if mode=="rolling":
                    np.testing.assert_array_equal(p[0], arrays[f"teacher_{seed}"][0])
                    np.testing.assert_array_equal(p[1:,:,:20],p[:-1,:,10:30])
                for ci in range(2):
                    rows.append({"mode":mode,"seed":seed,"chain":ci,"metrics":score(p[:,ci],g[:,ci],bank)})
                status("EVALUATING",step=step,split=label,seed=seed,mode=mode)
        np.savez_compressed(OUT/f"{label}_step{step:04d}_outputs.npz", **arrays)
        result = {"step":step,"split":label,"cases":rows,
            "means":{mode:{k:float(np.mean([r["metrics"][k] for r in rows if r["mode"]==mode]))
                for k in rows[0]["metrics"] if k!="pass"} for mode in ("teacher","rolling")},
            "all_pass":all(r["metrics"]["pass"] for r in rows)}
        if label=="seen": result["fixed_bridge_losses"] = fixed_probe()
        save_json(f"{label}_step{step:04d}_report.json", result)
        return result
    def update(step):
        # Every two batches cover all sixteen fixed windows, in a fresh fixed permutation.
        order = np.random.default_rng(602925+(step-1)//2).permutation(16)
        ids = order[((step-1)%2)*8:((step-1)%2+1)*8].tolist()
        data,cond,sem = batch("seen",ids)
        optimizer.zero_grad(set_to_none=True)
        logs = losses(data,cond,sem,1100000+step,True)
        trainer.final_loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        optimizer.step()
        check_budget()
        return {"step":step,"indices_in_bank":ids,"losses":logs,"gradient_norm_before_clip":float(norm)}
    try:
        if smoke:
            baseline = fixed_probe()
            record = update(1)
            assert state_hash(model) != initial
            assert all(torch.isfinite(p).all() for p in model.parameters())
            assert {int(s["step"]) for s in optimizer.state.values()} == {1}
            data,_,_ = batch("seen",[0,8])
            prefix = condition(data[1])
            assert torch.count_nonzero(prefix["gt"][:,20:]) == 0
            assert not prefix["outpainting_mask"][:,20:].any()
            save_json("smoke.json", {"passed":True,"initial_state_sha256":initial,
                "fixed_initial_losses":baseline,"one_update":record,
                "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                "seconds":time.perf_counter()-started,"retained_weights":False})
            status("SMOKE_PASSED")
            return
        smoke_report = json.loads((OUT/"smoke.json").read_text())
        assert initial == smoke_report["initial_state_sha256"]
        history = [evaluate(0)]
        status("TRAINING",step=0,total=2048)
        final_step = 0
        for step in range(1,2049):
            # Reserve final checkpoint/paired assessment time instead of overrunning.
            if time.perf_counter()-started > MAX_SECONDS-180:
                status("UPDATE_BUDGET_REACHED",step=step-1)
                break
            row = update(step)
            final_step = step
            with (OUT/"training.jsonl").open("a",encoding="utf-8") as stream:
                stream.write(json.dumps(row)+"\n")
            if step%32==0 or step==1:
                status("TRAINING",step=step,total=2048,loss=row["losses"]["final_loss"])
            if step in MILESTONES:
                history.append(evaluate(step))
                if len(history)>1 and history[-1]["all_pass"] and history[-2]["all_pass"]:
                    status("EARLY_SUCCESS",step=step)
                    break
        if history[-1]["step"] != final_step:
            history.append(evaluate(final_step))
        model.eval()
        final_state = state_hash(model)
        config = {k:(str(v) if isinstance(v,torch.device) else v) for k,v in vars(opt).items()}
        torch.save({"encoder":model.state_dict(),"opt_encoder":optimizer.state_dict(),"config":config,
            "step":final_step,"scope":"MEMORIZATION_BENCHMARK_NOT_PRODUCTION",
            "protocol_sha256":digest(OUT/"protocol.json"),"source_hashes":protocol["source_hashes"]},
            OUT/"final_benchmark.tar")
        heldout = evaluate(final_step,"heldout_train")
        assert state_hash(model) == final_state
        assert source_hashes() == protocol["source_hashes"]
        report = {"status":"BOUNDED_BENCHMARK_COMPLETE_NOT_PRODUCTION", "updates":final_step,
            "initial_state_sha256":initial,"final_state_sha256":final_state,
            "checkpoint_sha256":digest(OUT/"final_benchmark.tar"),"history":history,"heldout":heldout,
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
            "seconds":time.perf_counter()-started,"source_unchanged":True,
            "limitations":protocol["limitations"]}
        save_json("report.json",report)
        status("COMPLETE",step=final_step,seen_all_pass=history[-1]["all_pass"],heldout_all_pass=heldout["all_pass"])
    except Exception as error:
        save_json("stop.json",{"error":repr(error),"smoke":smoke,"seconds":time.perf_counter()-started})
        status("STOP",error=repr(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","smoke","run"))
    args = parser.parse_args()
    try:
        if args.stage == "prepare": prepare()
        else: main_run(smoke=args.stage=="smoke")
    except Exception as error:
        if OUT.exists():
            save_json("startup_or_run_error.json", {"stage":args.stage,"error":repr(error)})
        raise
