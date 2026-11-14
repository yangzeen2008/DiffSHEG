"""Run the E9 gradient-only expression-condition ablation in an isolated entry."""
from __future__ import annotations

import ast
import copy
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assets import e9_expression_gesture_ablation as base
from assets import official_e9_rolling as rolling
from assets.e582_expression_input_ablation_v1 import EXPECTED_SHA256, PRODUCTION

ARMS = ("retained", "open")
PROTOCOL = ROOT / "paper-workbench/records/2026-11-14-e9-expression-detach-ablation-protocol.md"
PROTOCOL_SHA = "9457d08e58aa1d797bf005086a5520257e62ecf52c74fe5880cc13f5c8747e42"
PRIOR_PLAN = ROOT / "logs/e9_expression_gesture_ablation_20261114_v2/plan.json"
PRIOR_SHA = "db4fe6c12f942acd59813e788319753d88cee488b5373c5bda810fad3194fe54"
read, write, sha, require = base.read, base.write, base.sha, base.require
digest = base.nested_tensor_hash
train = base.train_or_verify
ATOL, RTOL, FP32_ULPS = 1e-6, 1e-4, 16
BLOCK_RTOL, FP32_ATOL = 5e-4, 1e-5
PARTS = ("expression", "gesture", "shared")


def method_unit():
    source = ROOT / PRODUCTION
    require(sha(source) == EXPECTED_SHA256, "Production source identity")
    tree = ast.parse(source.read_bytes())
    cls = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == "UniDiffuser")
    original = next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == "_forward_impl")
    replacement = copy.deepcopy(original)
    expected = ast.dump(ast.parse("expr_cond = (expression - t_expand * exp_noise_t).detach()").body[0])
    matches = [node for node in ast.walk(replacement) if isinstance(node, ast.Assign) and ast.dump(node) == expected]
    require(len(matches) == 1, "Unique live x0 handoff")
    node = matches[0]
    original_rhs = node.value
    node.value = ast.parse(
        "(expression - t_expand * exp_noise_t) if self.experimental_expression_route == 'open' "
        "else (expression - t_expand * exp_noise_t).detach()", mode="eval").body
    new_rhs = node.value
    node.value = original_rhs
    require(ast.dump(original) == ast.dump(replacement), "Changes beyond x0 handoff")
    node.value = new_rhs
    replacement.body[:0] = ast.parse("""
if self.experimental_expression_route not in ('retained', 'open'):
    raise ValueError('Explicit expression detach arm required')
if sqrt_alphas is not None or not self.opt.fm_prefix_condition or self.opt.fm_expression_condition != 'x0':
    raise ValueError('The E9 detach contrast requires FM x0 with prefix conditioning')
""").body
    return ast.fix_missing_locations(ast.Module(body=[replacement], type_ignores=[]))


def load_experimental_class():
    import models.transformer as production

    namespace = dict(vars(production))
    exec(compile(method_unit(), PRODUCTION + ":E9-detach", "exec"), namespace)
    return type("E9DetachUniDiffuser", (production.UniDiffuser,),
                {"_forward_impl": namespace["_forward_impl"], "experimental_expression_route": None})


def prepare(directory):
    require(sha(PRIOR_PLAN) == PRIOR_SHA and sha(PROTOCOL) == PROTOCOL_SHA, "Frozen protocols")
    require(sha(rolling.E9) == base.E9_SHA, "E9 checkpoint identity")
    old = read(PRIOR_PLAN)
    rolling.check_bindings(old["source_and_metadata_sha256"])
    rolling.check_bindings(old["evaluation_inputs_sha256"])
    method_unit()
    configuration = dict(old, arms=list(ARMS), mechanism="free_prediction_stop_gradient",
                         prior_schedule_plan_sha256=PRIOR_SHA,
                         gradient_atol=ATOL, gradient_rtol=RTOL, fp32_scale_factor=FP32_ULPS,
                         block_gradient_rtol=BLOCK_RTOL, fp32_coordinate_atol=FP32_ATOL, diagnostic_examples=[23047, 24931],
                         diagnostic_contexts=[0, 20], verification_train_microbatches=2)
    configuration["source_and_metadata_sha256"].update(rolling.bindings([Path(__file__), PROTOCOL, PRIOR_PLAN]))
    directory.mkdir(exist_ok=False)
    write(directory / "plan.json", configuration)


def partitions(names):
    groups = {part: [] for part in PARTS}
    for index, name in enumerate(names):
        prefix = name.split(".")[0]
        mapping = {"encoder_exp": "expression", "encoder_ges": "gesture",
                   "encoder_aud": "shared", "time_embed": "shared"}
        require(prefix in mapping, f"Unexpected parameter group {name}")
        groups[mapping[prefix]].append(index)
    require(all(groups.values()), "All parameter partitions required")
    return groups


def context(torch, device, trainer, batch, known, seed_value, capture=False):
    base.seed(torch, device, seed_value)
    motion = torch.cat((batch["pose_axis_angle"], batch["facial"]), dim=-1).to(device)
    target = torch.zeros_like(motion)
    target[:, :known] = motion[:, :known]
    mask = torch.zeros_like(target, dtype=torch.bool)
    mask[:, :known] = True
    flags = {"gt": target, "outpainting_mask": mask}
    trainer.in_sem = batch["sem"].to(device)
    model = trainer.encoder
    figures = {}
    handles = []
    if capture:
        def root_input(_model, args, kwargs):
            figures.update(state=args[0], times=kwargs["timesteps"])
        def gesture_input(_model, args):
            figures["handoff"] = args[2]
        def expression_output(_model, _args, output):
            figures["expression"] = output
        handles = [
            model.register_forward_pre_hook(root_input, with_kwargs=True),
            model.encoder_ges.register_forward_pre_hook(gesture_input),
            model.encoder_exp.register_forward_hook(expression_output),
        ]
    try:
        trainer.forward([batch["aud_feat"], motion, trainer.one_hot(batch["id"], trainer.opt.speaker_dim)],
                        add_cond={"pretrain_aud_feat": batch["pretrain_aud_feat"].to(device)}, inpaint_dict=flags)
        losses = trainer.backward_G()
    finally:
        for handle in handles:
            handle.remove()
    require(len(trainer.loss_terms) == 9 and all(math.isfinite(v) for v in losses.values()), "Finite original nine losses")
    return figures, flags, losses


def audit_gradients(torch, device, trainer, dataset):
    from models.transformer import UniDiffuser

    model = trainer.encoder
    names, params = zip(*model.named_parameters())
    groups = partitions(names)
    buffers = [(live, live.detach().clone()) for live in model.buffers()]
    require(len(params) == len({id(p) for p in params}) == 552, "Parameter membership")
    batch = torch.utils.data.default_collate([dataset[23047], dataset[24931]])
    saved_route = model.experimental_expression_route
    trainer.epoch = 10

    def reset_buffers():
        with torch.no_grad():
            for live, saved in buffers:
                live.copy_(saved)

    def host(items):
        return [item.detach().cpu() if item is not None else None for item in items]

    def snapshot(figures, flags, losses):
        return dict(forward=digest([figures["handoff"].detach(), trainer.fake_noise.detach(),
                                   flags, trainer.fm_prefix_condition, figures["state"].detach(),
                                   figures["times"]], torch),
                    losses=losses, rng=base.rng_digest(torch, device),
                    buffers=digest(tuple(model.buffers()), torch))

    def reference_cotangent(figures, free, t):
        handoff, exp = figures["handoff"], figures["expression"]
        full, d_handoff = torch.autograd.grad(trainer.final_loss, (trainer.fake_noise, handoff), retain_graph=True)
        lam = d_handoff[..., -51:].detach()
        added = host(torch.autograd.grad(exp, params, -t * torch.where(free, lam, 0.),
                                         retain_graph=True, allow_unused=True))
        audio_params = tuple(params[i] for i, name in enumerate(names) if name.startswith("encoder_aud."))
        gesture = torch.cat((full[..., :141], torch.zeros_like(full[..., 141:])), dim=-1)
        audio_grads = torch.autograd.grad(trainer.fake_noise, audio_params, gesture,
                                          retain_graph=True, allow_unused=True)
        nonzero_audio = sum(item is not None and bool(torch.count_nonzero(item)) for item in audio_grads)
        return added, nonzero_audio

    def compare(detached, opened, reference):
        stats = {}
        for group, indices in groups.items():
            norm = error = scale = 0.
            max_error = nonzero = max_bound_ratio = original_coordinate_exceedances = 0
            for i in indices:
                a, b, d = detached[i], opened[i], reference[i]
                require(a is not None and b is not None, f"Missing original gradient {names[i]}")
                if d is None:
                    require(torch.equal(a, b), f"Unexpected gradient delta {names[i]}")
                    continue
                observed = b.double() - a.double()
                expected = d.double()
                residual = observed - expected
                # The difference subtracts two independently accumulated FP32 gradients.
                local_scale = a.double().abs() + b.double().abs()
                bound = (ATOL + RTOL * torch.maximum(observed.abs(), expected.abs())
                         + FP32_ULPS * torch.finfo(torch.float32).eps * local_scale)
                worst = (residual.abs() / bound).max().item()
                max_bound_ratio = max(max_bound_ratio, worst)
                original_coordinate_exceedances += int((residual.abs() > bound).sum().item())
                require(bool((residual.abs() <= bound + FP32_ATOL).all()),
                        f"FP32 coordinate envelope exceeded at {names[i]}: residual={residual.abs().max().item():.8g}, "
                        f"gradient scale={local_scale.max().item():.8g}, original allowance ratio={worst:.6g}")
                norm += expected.square().sum().item()
                error += residual.square().sum().item()
                scale += a.double().square().sum().item() + b.double().square().sum().item()
                max_error = max(max_error, residual.abs().max().item())
                nonzero += bool(torch.count_nonzero(d))
            norm, error, scale = math.sqrt(norm), math.sqrt(error), math.sqrt(scale)
            block_limit = BLOCK_RTOL * norm + FP32_ULPS * torch.finfo(torch.float32).eps * scale
            require(error <= block_limit, f"Chain-rule block {group}: residual={error}, allowance={block_limit}")
            stats[group] = dict(reference_l2=norm, error_l2=error, original_scale_l2=scale, max_abs=max_error,
                                nonzero_tensors=nonzero, parameters=len(indices), block_limit=block_limit,
                                coordinate_scale_allowance_exceedances=original_coordinate_exceedances,
                                coordinate_scale_allowance_max_ratio=max_bound_ratio)
        return stats

    reports = []
    try:
        for known in (0, 20):
            reset_buffers()
            model._forward_impl = UniDiffuser._forward_impl.__get__(model)
            try:
                figures, flags, losses = context(torch, device, trainer, batch, known, 921234, capture=True)
                production = snapshot(figures, flags, losses)
            finally:
                del model._forward_impl
            del figures
            reset_buffers()
            model.experimental_expression_route = "retained"
            figures, flags, losses = context(torch, device, trainer, batch, known, 921234, capture=True)
            require(snapshot(figures, flags, losses) == production, "Retained differs from production")
            t = (figures["times"] / 1000.).to(figures["expression"].dtype).view(-1, 1, 1)
            mask = flags["outpainting_mask"][..., -51:]
            require(bool((t > 0).all()) and bool((~mask).any()), "Probe requires nonzero time and free coordinates")
            require(torch.equal(figures["handoff"][..., -51:][mask], flags["gt"][..., -51:][mask]),
                    "Known condition value")
            reference, audio_nonzero = reference_cotangent(figures, ~mask, t)
            require(audio_nonzero > 0, "Direct gesture-to-shared-audio gradient missing")
            retained = host(torch.autograd.grad(trainer.final_loss, params))
            del figures, t
            reset_buffers()
            model.experimental_expression_route = "open"
            figures, flags, losses = context(torch, device, trainer, batch, known, 921234, capture=True)
            require(snapshot(figures, flags, losses) == production, "Open forward differs")
            exp, handoff = figures["expression"], figures["handoff"]
            cond = handoff[..., -51:]
            known_pullback = torch.autograd.grad(cond, exp, mask.to(cond.dtype), retain_graph=True)[0]
            free_pullback = torch.autograd.grad(cond, exp, (~mask).to(cond.dtype), retain_graph=True)[0]
            t = (figures["times"] / 1000.).to(cond.dtype).view(-1, 1, 1)
            require(torch.count_nonzero(known_pullback).item() == 0, "Known prediction leakage")
            require(torch.equal(free_pullback, -t * (~mask)), "Free prediction derivative")
            opened = host(torch.autograd.grad(trainer.final_loss, params))
            checked = compare(retained, opened, reference)
            require(all(checked[g]["reference_l2"] > 10 * (checked[g]["error_l2"]
                        + torch.finfo(torch.float32).eps * checked[g]["original_scale_l2"])
                        for g in ("expression", "shared")), "Added signal must exceed numerical floor")
            reports.append(dict(known_frames=known, forward=production, gradients=checked,
                                direct_audio_nonzero_tensors=audio_nonzero,
                                known_prediction_grad_nonzero=0, mask_known_count=mask.sum().item()))
            del figures, retained, opened, reference, exp, handoff, cond
    finally:
        model.experimental_expression_route = saved_route
        reset_buffers()
    return reports


def train_or_verify(torch, device, run, arm, plan_sha, verify):
    if not verify:
        return train(torch, device, run, arm, plan_sha, verify=False)
    trainer, dataset, anchor = base.restore_training(torch, device, arm)
    initial_encoder = digest(trainer.encoder.state_dict(), torch)
    initial_optimizer = digest(trainer.opt_encoder.state_dict(), torch)
    original_step = trainer.opt_encoder.step

    def prohibit(*args, **kwargs):
        raise RuntimeError("No optimizer step is permitted in verification")

    trainer.opt_encoder.step = prohibit
    probe = audit_gradients(torch, device, trainer, dataset) if arm == "retained" else None
    require(digest(trainer.encoder.state_dict(), torch) == initial_encoder, "Diagnostic changed encoder state")
    trainer.epoch = 10
    orders = base.make_orders(torch)
    draws, losses = [], []
    for index in range(2):
        row, step, random_state = base.backward_microbatch(torch, device, trainer, dataset, orders[0], 10, index, False)
        require(step == 0 and len(row) == 10 and all(math.isfinite(v) for v in row.values()), "Real zero-step microbatch")
        draws.append(random_state)
        losses.append(row)
    grads = [param.grad for param in trainer.encoder.parameters()]
    require(len(grads) == 552 and all(g is not None for g in grads), "Full-model backward")
    require(any(torch.count_nonzero(g).item() for g in grads), "Nonzero original gradients")
    gesture = digest([p.grad for name, p in trainer.encoder.named_parameters()
                      if name.startswith("encoder_ges.")], torch)
    trainer.clip_norm([trainer.encoder])
    require(digest(trainer.opt_encoder.state_dict(), torch) == initial_optimizer, "Adam changed")
    ckpt = base.load_checkpoint(rolling.E9, torch)
    require(all(torch.equal(p.detach().cpu(), ckpt["encoder"][name])
                for name, p in trainer.encoder.named_parameters()), "Parameters changed")
    require(sha(rolling.E9) == base.E9_SHA, "Parent SHA after verification")
    trainer.opt_encoder.step = original_step
    record = dict(arm=arm, plan_sha256=plan_sha, anchor=anchor, updates=0, microbatches=2,
                  draws=draws, losses=losses, gesture_preclip_sha256=gesture, gradient_probe=probe,
                  buffers_after=digest(tuple(trainer.encoder.buffers()), torch),
                  cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / (1 << 20),
                  cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / (1 << 20))
    if arm == "open":
        earlier = read(run / "verify_retained.json")
        for key in ("plan_sha256", "anchor", "draws", "losses", "gesture_preclip_sha256", "buffers_after"):
            require(record[key] == earlier[key], f"Paired training verification differs: {key}")
    write(run / f"verify_{arm}.json", record)


def compare_sources(retained, opened):
    forward = base_comparison(opened, retained)
    reverse = base_comparison(retained, opened)
    return dict(open_over_retained=forward, retained_over_open=reverse)


def base_comparison(candidate, control):
    require(len(candidate) == len(control) == 4, "Four source pairs")
    rows = []
    for a, b in zip(candidate, control):
        require((a["clip"], a["speaker_id"]) == (b["clip"], b["speaker_id"]), "Matched source")
        vals = [base.source_metrics(row["pooled_seeds"]["full"]) for row in (a, b)]
        require(all(math.isfinite(v) and v >= 0 for row in vals for v in row.values()), "Finite metrics")
        rows.append(dict(clip=a["clip"], speaker_id=a["speaker_id"], candidate=vals[0], control=vals[1]))
    require(len({r["clip"] for r in rows}) == 4 and sorted(r["speaker_id"] for r in rows) == [1, 1, 3, 3],
            "Frozen speaker balance")
    means = {arm: {k: math.fsum(r[arm][k] for r in rows) / 4 for k in rows[0][arm]}
             for arm in ("candidate", "control")}
    main = "arm_pose_rms_deg"
    wins = [r for r in rows if r["candidate"][main] < r["control"][main]]
    reduction = 1 - means["candidate"][main] / means["control"][main] if means["control"][main] else None
    primary = reduction is not None and reduction >= .05 and len(wins) >= 3 and {r["speaker_id"] for r in wins} == {1, 3}
    guards = {k: means["candidate"][k] <= means["control"][k] for k in means["candidate"] if k != main}
    return dict(status=("SUPPORTED_ON_FROZEN_PANEL" if all(guards.values()) else "TRADEOFF") if primary
                else "PRIMARY_NOT_SUPPORTED", primary_pass=primary, relative_reduction=reduction,
                source_wins=len(wins), guardrails_pass=guards, source_equal_means=means, pairs=rows)


def verification_generator():
    import inspect

    tree = ast.parse(inspect.getsource(base.generate))
    function = tree.body[0]
    require(function.name == "generate", "Original rolling entry")
    positions = [i for i, node in enumerate(function.body)
                 if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and isinstance(node.value.func, ast.Name) and node.value.func.id == "write"]
    require(len(positions) == 1, "Unique rolling receipt")
    function.body[positions[0]:positions[0]] = ast.parse("""
if verify:
    report["cold_sha256"] = hashlib.sha256(batches[0][:, 0].tobytes()).hexdigest()
    report["warm_sha256"] = hashlib.sha256(batches[0][:, 1].tobytes()).hexdigest()
    report["replay_sha256"] = hashlib.sha256(replay.tobytes()).hexdigest()
""").body
    namespace = dict(vars(base))
    exec(compile(ast.fix_missing_locations(tree), str(base.__file__) + ":paired-detach", "exec"), namespace)
    return namespace["generate"]


def launch(plan, run, verify):
    plan_sha = sha(plan)
    base.check_plan(plan, plan_sha)
    if not verify:
        base.require_verification(plan, plan_sha)
    run.mkdir(exist_ok=False)
    token = secrets.token_hex(24)
    write(run / "invocation.json", dict(plan_sha256=plan_sha, phase="verify" if verify else "run", launcher_token=token))
    env = {**os.environ, "DIFFSHEG_EDGE_LAUNCH_TOKEN": token}
    phases = [(phase, arm) for phase in (("verify", "verify_generate") if verify else ("train", "generate"))
              for arm in ARMS]
    if not verify:
        phases.append(("score", "retained"))
    started = time.monotonic()
    receipts = {}
    try:
        for phase, arm in phases:
            name = f"{phase}_{arm}"
            if phase == "generate" and arm == "retained":
                paired = [read(run / f"train_{key}.json") for key in ARMS]
                require(all(paired[0][key] == paired[1][key] for key in ("anchor", "random_schedule")),
                        "Formal training schedules differ")
            cmd = [sys.executable, str(Path(__file__).resolve()), "worker", "--directory", str(run),
                   "--plan", str(plan), "--plan-sha", plan_sha, "--worker-phase", phase, "--arm", arm]
            with (run / f"{name}.log").open("x", encoding="utf-8") as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               timeout=base.LIMITS["verify" if phase == "verify_generate" else phase], check=True)
            artifact = run / ("metrics.json" if phase == "score" else f"{name}.json")
            receipts[artifact.name] = sha(artifact)
            print(f"{name} passed", flush=True)
        if verify:
            names = ("plan_sha256", "root_calls", "encoder_sha256", "cold_sha256",
                     "warm_sha256", "replay_sha256", "training_updates")
            retained, opened = [read(run / f"verify_generate_{arm}.json") for arm in ARMS]
            require(all(retained[key] == opened[key] for key in names), "Cross-arm rolling mismatch")
    except Exception as exc:
        write(run / "STOP.json", dict(phase=name, error=repr(exc), valid_receipts=receipts,
                                     wall_seconds=time.monotonic() - started))
        raise
    if verify:
        write(plan.parent / "verification.json", dict(status="PASS_ZERO_UPDATE", plan_sha256=plan_sha,
              run=str(run), wall_seconds=time.monotonic() - started, receipt_hashes=receipts))
    else:
        write(run / "completion.json", dict(status="COMPLETE", plan_sha256=plan_sha,
              metrics_sha256=receipts["metrics.json"], wall_seconds=time.monotonic() - started))


if __name__ == "__main__":
    # This dedicated process reuses the bound input-ablation training and scoring pipeline.
    base.ARMS = ARMS
    base.load_experimental_class = load_experimental_class
    base.prepare = prepare
    base.launch = launch
    base.train_or_verify = train_or_verify
    base.compare_sources = compare_sources
    base.generate = verification_generator()
    base.main()
