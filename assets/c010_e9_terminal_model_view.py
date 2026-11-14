"""Apply the two terminal-history changes only at the original FM model boundary."""
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

from assets import c010_e9_history_prefix_path_isolation as isolate
from assets import c010_e9_terminal_prefix_dual_path as dual


pair, joint, med = dual.pair, dual.joint, dual.med
ROOT, CURRENT = dual.ROOT, dual.CURRENT
SOURCE = dual.OUT / 'final_state.json'
SOURCE_SHA = '6ff2f813ca8fd8c366931cf6634c4672c3c4a6757cd7f6ec5a0beb47cfa3f192'
ISOLATE_SHA = 'a9f4b112aba245066d6bca327555f2bcd0917381334f8185b2d4c15eec787911'
OUT = ROOT / 'logs/c010_fm_e9_terminal_model_view_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_MODEL_VIEW_ENDPOINT_ISOLATION'
SHAPE, KNOWN, POSE, COMMIT = isolate.SHAPE, isolate.KNOWN, isolate.POSE, isolate.COMMIT
TERMINAL = slice(17, 20)
RIGHT = dual.previous.token.reentry.RIGHT
LIMIT_SECONDS = 60
CELLS = ('native', 'noop', 'explicit_only', 'hard_view_only', 'dual_view', 'oracle')


def sample_terminal_view(sampler, model, *, hard_condition, reference_pose, model_kwargs, device,
                         restore_explicit=True, restore_hard_view=True):
    """Leave the solver history untouched and substitute terminal right-arm model inputs."""
    import torch

    gt = hard_condition['gt']
    target = gt[:, TERMINAL, RIGHT]
    pair.require(reference_pose.shape == target.shape and reference_pose.dtype == gt.dtype
                 and reference_pose.device == gt.device and torch.isfinite(reference_pose).all().item(),
                 'Reference matches the three known right-arm frames')
    explicit = gt[:, :KNOWN, :POSE].clone()
    if restore_explicit:
        explicit[:, TERMINAL, RIGHT] = reference_pose
    difference = target - reference_pose

    def field(x, *, timesteps, **kwargs):
        if restore_hard_view:
            x = x.clone()
            coefficient = (1 - timesteps.to(dtype=x.dtype) / 1000).reshape(-1, 1, 1)
            x[:, TERMINAL, RIGHT] -= coefficient * difference
        return model(x, timesteps=timesteps, **kwargs)

    return isolate.sample_paths(sampler, field, hard_condition=hard_condition, explicit_pose=explicit,
                                model_kwargs=model_kwargs, device=device)


def exercise(sampler, torch):
    original = torch.linspace(-.3, .4, SHAPE[1] * SHAPE[2]).reshape(SHAPE)
    factual = original.clone()
    factual[:, 15:20, RIGHT] += .25
    oracle = factual.clone()
    oracle[:, TERMINAL, RIGHT] = original[:, TERMINAL, RIGHT]
    mask = torch.zeros_like(original, dtype=torch.bool)
    mask[:, :KNOWN] = True
    changed_indices = torch.zeros_like(mask)
    changed_indices[:, TERMINAL, RIGHT] = True
    initial = torch.linspace(-.6, .4, original.numel()).reshape_as(original)
    noise = torch.linspace(.55, -.45, original.numel()).reshape_as(original)
    times = isolate.scheduled_times(sampler.sample_steps, torch)
    marker = object()
    kwargs = {'y': marker, 'marker': marker}
    native_sample = sampler.sample_with_inpaint
    tolerance = dict(atol=1e-7, rtol=1e-6)

    def run(cell):
        hard = oracle if cell == 'oracle' else factual
        condition = {'gt': hard, 'outpainting_mask': mask}
        wants_explicit = cell in ('explicit_only', 'dual_view', 'oracle')
        wants_hard_view = cell in ('hard_view_only', 'dual_view', 'oracle')
        expected_y = oracle if wants_explicit else factual
        expected_x = oracle if wants_hard_view else factual
        draws, trace, raw = [], [], []

        def draw_a(*shape, device):
            pair.require(shape == SHAPE and torch.device(device).type == 'cpu', 'Original draw A contract')
            draws.append('A')
            return initial.clone()

        def draw_b(template):
            pair.require(template is hard, 'Original hard history owns draw B')
            draws.append('B')
            return noise.clone()

        def trace_solver(field, shape, model_kwargs, inpaint_dict, progress, device):
            pair.require(inpaint_dict is condition and model_kwargs is kwargs, 'Original solver condition and caller arguments')

            def traced(x, **model_args):
                t = times[len(raw)]
                pair.require(torch.equal(x[mask], ((1 - t) * hard + t * noise)[mask]), 'Unmodified native hard stage')
                saved = x.clone()
                raw.append(saved)
                velocity = field(x, **model_args)
                pair.require(torch.equal(x, saved), 'Wrapper does not mutate the solver tensor')
                return velocity

            return native_sample(traced, shape, model_kwargs, inpaint_dict, progress, device)

        def model(x, timesteps, y, marker):
            t = times[len(trace)]
            pair.require(marker is kwargs['marker'] and torch.equal(timesteps, torch.full((1,), t) * 1000),
                         'Unmodified native timesteps and unrelated arguments')
            pair.require(torch.equal(y['gt'], expected_y) and torch.equal(y['outpainting_mask'], mask), 'Exact explicit view')
            pair.require(torch.equal(x[~changed_indices], raw[-1][~changed_indices]) and torch.allclose(
                         x[changed_indices], ((1 - t) * expected_x + t * noise)[changed_indices], **tolerance),
                         'Only selected model-view cells change and retain common noise')
            trace.append((x.clone(), y['gt'].clone()))
            velocity = .07 * x
            velocity[:, :, RIGHT] += .13 * x[:, TERMINAL, RIGHT].mean(1, keepdim=True)
            velocity[:, :, RIGHT] += .19 * y['gt'][:, TERMINAL, RIGHT].mean(1, keepdim=True)
            return velocity

        with patch.object(torch, 'randn', draw_a), patch.object(torch, 'randn_like', draw_b), patch.object(
                sampler, 'sample_with_inpaint', side_effect=trace_solver):
            if cell in ('native', 'oracle'):
                output = sampler.sample_with_inpaint(model, SHAPE, kwargs, condition, False, 'cpu')
            else:
                output = sample_terminal_view(sampler, model, hard_condition=condition, reference_pose=original[:, TERMINAL, RIGHT],
                                              model_kwargs=kwargs, device='cpu', restore_explicit=wants_explicit,
                                              restore_hard_view=wants_hard_view)
        pair.require(draws == ['A', 'B'] and len(raw) == len(trace) == len(times), 'Expected draws and native stage count')
        pair.require(torch.equal(output[mask], hard[mask]) and kwargs['y'] is marker, 'Exact final hard endpoint and caller ownership')
        return output, trace, raw

    runs = {cell: run(cell) for cell in CELLS}
    native, native_trace, _ = runs['native']
    noop, noop_trace, _ = runs['noop']
    combined, combined_trace, combined_raw = runs['dual_view']
    ideal, ideal_trace, _ = runs['oracle']
    pair.require(torch.equal(native, noop) and all(torch.equal(a, b) for x, y in zip(native_trace, noop_trace) for a, b in zip(x, y)),
                 'No-op trajectory matches native bit for bit')
    pair.require(torch.equal(combined[mask], native[mask]) and not torch.equal(combined[mask], ideal[mask]),
                 'Combined model view preserves factual endpoint, oracle moves it')
    pair.require(torch.allclose(combined[~mask], ideal[~mask], **tolerance) and all(
        torch.allclose(x[0], y[0], **tolerance) and torch.equal(x[1], y[1]) for x, y in zip(combined_trace, ideal_trace)),
        'Combined model view reproduces oracle at all fields and all free outputs')
    pair.require(torch.equal(combined_trace[0][0], combined_raw[0]) and not torch.equal(
        combined_trace[-1][0][changed_indices], combined_raw[-1][changed_indices]), 'Hard correction zero at t=1 and active at t=0')
    commit_mse = {}
    for cell in ('explicit_only', 'hard_view_only', 'dual_view'):
        output = runs[cell][0]
        pair.require(torch.equal(output[:, KNOWN:, POSE:], native[:, KNOWN:, POSE:]), 'Fixture holds free expression exactly')
        commit_mse[cell] = float((output[:, COMMIT, RIGHT] - native[:, COMMIT, RIGHT]).square().mean())
    pair.require(all(value > 0 for value in commit_mse.values()), 'Each input path reaches the free synthetic commitment')
    return dict(cells=CELLS, steps_each=sampler.sample_steps, draws_each=['A', 'B'], field_calls=len(CELLS) * len(times),
                exact_solver_endpoints=len(CELLS), exact_noop_stages=len(times), oracle_model_stages=len(times),
                max_oracle_free_delta=float((combined[~mask] - ideal[~mask]).abs().max()), synthetic_commit_mse=commit_mse)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(isolate.__file__) == ISOLATE_SHA,
                 'Bound v853 and original solver wrapper')
    prior = joint.read(SOURCE)
    pair.require(prior['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == prior['current_sha256']
                 and not dual.attention.pending.RUN.exists(), 'Live v853 entry with no active continuation')
    pair.read_bound(prior['prior_stop'])
    med.bound_json(prior['result'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        fixture_samples=1, cells=CELLS, rk4_steps_each=50, field_calls=1200, cpu_threads=1, limit_seconds=LIMIT_SECONDS,
        terminal_frames=[TERMINAL.start, TERMINAL.stop], channels=[RIGHT.start, RIGHT.stop],
        hypothesis='Dual model view matches the moved-endpoint oracle in free output within 1e-7 absolute and 1e-6 relative tolerance while retaining the factual solver endpoints exactly.',
        stop='Failed binding, invariant or 60-second CPU budget. Keep STOP. No automatic retry.',
        recovery='Publish only after a complete result with no STOP.', full_model_calls=0, training_steps=0, quality_rows=0))
    try:
        import torch
        from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

        route_dataset_leaves()
        from models.flow_matching import FlowMatching

        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        pair.source_check(info)
        cfg = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
        pair.require(cfg['fm_solver'] == 'rk4' and cfg['fm_sample_steps'] == 50 and cfg['fm_prefix_condition']
                     and cfg['split_pos'] == POSE and cfg['fm_transition_blend'] == cfg['fm_rotation_speed_limit_deg']
                     == cfg['fm_rotation_smoothing_strength'] == 0, 'Original E9 solver and no post-repair')
        sampler = FlowMatching(SimpleNamespace(**dict(cfg, device='cpu', mean_pose_path=None)))
        result = exercise(sampler, torch)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and torch.equal(rng, torch.get_rng_state())
                     and not torch.cuda.is_initialized(), 'Bounded CPU execution without RNG drift')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_TERMINAL_MODEL_VIEW_ENDPOINT_FIXTURE', result=result,
            seconds=round(time.monotonic() - started, 3), full_model_calls=0, training_steps=0, weights_loaded=0,
            label_reads=0, quality_rows=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
