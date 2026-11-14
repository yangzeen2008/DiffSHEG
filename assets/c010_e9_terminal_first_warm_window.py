"""Isolated first warm window for the endpoint-preserving terminal history contrast."""
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from assets import c010_e9_first_free_frame_full_cost as prior
from assets import c010_e9_terminal_model_view as view


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'f7bedcd58fa7096f6fa16ae35f96ae5ae34af6271071176cfe305c173813c230'
VIEW_SHA = '6b55042ebf21aadb7ef49751b82861af71c9e436daf90f442962773f0e1c1bcf'
OUT = ROOT / 'logs/c010_fm_e9_terminal_first_warm_window_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_MODEL_VIEW_FIRST_WARM_WINDOW_CONTRACT'
ARMS = {'native': (False, False), 'noop': (False, False), 'explicit_only': (True, False),
        'hard_view_only': (False, True), 'dual_view': (True, True)}
NEW_ARMS = ('explicit_only', 'hard_view_only', 'dual_view')
WINDOW = 1
SEED = 1234 + WINDOW
FIELDS = 200
FIXTURE_SECONDS = 60


def verified_inputs(info, states, np):
    baseline, own, arm = prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE,
        states[833]['new_capture_barrier'], med.current_run.factorial.OUT, states[837]['generation'], np)
    complete = states[845]
    anchor = np.load(pair.read_bound(complete['right_history_capture']), allow_pickle=False)
    receipt = med.bound_json(complete['right_history_receipt'])
    factual = baseline[10:30].copy()
    factual[:, view.RIGHT] = own[10:30, view.RIGHT]
    reference = baseline[10:30][view.TERMINAL, view.RIGHT].copy()
    pair.require(anchor.shape == (60, 192) and anchor.dtype == np.float32 and np.isfinite(anchor).all()
                 and np.array_equal(anchor[:30], own[:30]) and pair.array_hash(anchor) == receipt['committed_sha256']
                 and pair.array_hash(anchor[:30]) == receipt['first_sha256']
                 and pair.array_hash(factual) == receipt['second_window_history_sha256']
                 and receipt['draws'] == arm['draws'][1:] and receipt['fields'] == 600 and receipt['label_reads'] == 0,
                 'Exact completed right-history anchor and first warm window inputs')
    features, conditions_sha = pair.conditions(info, np)
    pair.require(conditions_sha == receipt['conditions_sha256'], 'Original conditioning digest')
    return factual, reference, anchor, features, receipt


def make_inputs(history, features, config, torch, device):
    context = torch.zeros(view.SHAPE, device=device)
    context[:, :view.KNOWN] = torch.from_numpy(history).to(device)
    mask = torch.zeros_like(context, dtype=torch.bool)
    mask[:, :view.KNOWN] = True
    condition = dict(gt=context, outpainting_mask=mask)

    def feature(name):
        return torch.from_numpy(features[name][WINDOW:WINDOW + 1].copy()).to(device)

    kwargs = dict(audio_emb=feature('aud_feat'), length=torch.full((1,), 34, dtype=torch.long, device=device),
                  person_id=torch.nn.functional.one_hot(feature('id').long().reshape(-1), config['speaker_dim']).float(),
                  add_cond={'pretrain_aud_feat': feature('pretrain_aud_feat')}, y=condition, pe_type=config['PE'])
    return condition, kwargs


def recorded_draws(torch, device, expected):
    """Reproduce CUDA draws under the original default-generator API, then restore RNG."""
    pair.require(device.type == 'cuda' and device.index is not None, 'Recorded noise requires the bound CUDA device')
    with torch.random.fork_rng(devices=[device.index]):
        torch.default_generator.manual_seed(SEED)
        with torch.cuda.device(device):
            torch.cuda.manual_seed(SEED)
        initial = torch.randn(*view.SHAPE, device=device)
        known = torch.randn_like(torch.zeros(view.SHAPE, device=device))
    draw_digests = [[name, pair.array_hash(tensor), pair.array_hash(tensor)] for name, tensor in zip(('A', 'B'), (initial, known))]
    pair.require(draw_digests == expected, 'Historical first warm window noise SHA')
    return initial, known


def sample_window(sampler, model, *, name, condition, kwargs, reference, draws, device, field_guard):
    """Run exactly one original 50-step RK4 window with externally guarded fields."""
    import torch

    pair.require(name in ARMS and sampler.use_rk4 and sampler.prefix_condition and sampler.sample_steps == 50,
                 'Exact first warm-window solver contract')
    gt, mask = condition['gt'], condition['outpainting_mask']
    pair.require(all(t.shape == gt.shape and t.device == gt.device and t.dtype == gt.dtype for t in draws), 'Common draw tensors')
    calls = 0
    consumed = []

    def checked_model(x, **model_args):
        nonlocal calls
        calls += 1
        pair.require(calls <= FIELDS, 'Window field budget exceeded')
        field_guard(calls)
        return model(x, **model_args)

    def draw_a(*shape, device):
        pair.require(shape == view.SHAPE and torch.device(device) == gt.device and not consumed, 'Exact original draw A API and order')
        consumed.append('A')
        return draws[0].clone()

    def draw_b(template):
        pair.require(template is gt and consumed == ['A'], 'Exact original draw B API and order')
        consumed.append('B')
        return draws[1].clone()

    with patch.object(torch, 'randn', draw_a), patch.object(torch, 'randn_like', draw_b):
        if name == 'native':
            output = sampler.sample_with_inpaint(checked_model, view.SHAPE, kwargs, condition, False, device)
        else:
            explicit, hard_view = ARMS[name]
            output = view.sample_terminal_view(sampler, checked_model, hard_condition=condition, reference_pose=reference,
                                               model_kwargs=kwargs, device=device, restore_explicit=explicit, restore_hard_view=hard_view)
    pair.require(consumed == ['A', 'B'] and calls == FIELDS and output.shape == gt.shape and output.dtype == gt.dtype
                 and torch.isfinite(output).all().item() and torch.equal(output[mask], gt[mask]), 'Complete capture and exact hard history')
    return output, calls


def fixed_tail_probe(anchor, window, history, np):
    """Build a metric input with only frames 30–39 changed and a fixed observed tail."""
    pair.require(window.shape == view.SHAPE and window.dtype == anchor.dtype and np.isfinite(window).all()
                 and np.array_equal(window[0, :view.KNOWN], history), 'Complete first warm-window receipt')
    result = anchor.copy()
    result[30:40] = window[0, view.COMMIT]
    return result


def fixture(info, states, config):
    import numpy as np
    import torch
    from assets.e580_paired_recipe_methods_v1 import route_dataset_leaves

    route_dataset_leaves()
    from models.flow_matching import FlowMatching

    torch.set_num_threads(1)
    rng = torch.get_rng_state()
    history, target, anchor, features, receipt = verified_inputs(info, states, np)
    cpu = torch.device('cpu')
    condition, kwargs = make_inputs(history, features, config, torch, cpu)
    reference = torch.from_numpy(target[None].copy())
    sampler = FlowMatching(SimpleNamespace(**dict(config, device=cpu, mean_pose_path=None)))
    grid = torch.linspace(-.4, .6, condition['gt'].numel()).reshape(view.SHAPE)
    draws = (grid, grid.flip(1))
    output = {}

    def field(x, *, y, **model_args):
        pair.require(model_args['audio_emb'] is kwargs['audio_emb'] and model_args['add_cond'] is kwargs['add_cond'], 'Real bound condition arguments')
        out = .08 * x
        out[:, :, view.RIGHT] += .11 * x[:, view.TERMINAL, view.RIGHT].mean(1, keepdim=True)
        out[:, :, view.RIGHT] += .17 * y['gt'][:, view.TERMINAL, view.RIGHT].mean(1, keepdim=True)
        return out

    for name in ARMS:
        stages = []
        data, count = sample_window(sampler, field, name=name, condition=condition, kwargs=kwargs, reference=reference,
                                    draws=draws, device=cpu, field_guard=stages.append)
        pair.require(stages == list(range(1, FIELDS + 1)) and count == FIELDS, 'Full per-stage guard coverage')
        output[name] = data
        diagnostic = fixed_tail_probe(anchor, data.numpy(), history, np)
        pair.require(np.array_equal(diagnostic[:30], anchor[:30]) and np.array_equal(diagnostic[40:], anchor[40:])
                     and np.array_equal(diagnostic[30:40], data[0, view.COMMIT].numpy()), 'Only first warm commit enters metric probe')
    pair.require(torch.equal(output['native'], output['noop']) and all(not torch.equal(output[name][:, view.COMMIT],
                 output['native'][:, view.COMMIT]) for name in NEW_ARMS), 'Native no-op parity and all intervention routes')
    pair.require(torch.equal(rng, torch.get_rng_state()) and not torch.cuda.is_initialized(), 'No RNG drift or CUDA in fixture')
    return dict(fixture_field_calls=len(ARMS)*FIELDS, verified_arm_count=len(ARMS), fixture_exact_noop=True,
                first_sha256=receipt['first_sha256'], history_sha256=receipt['second_window_history_sha256'],
                condition_sha256=receipt['conditions_sha256'], expected_cuda_draws=receipt['draws'][0],
                anchor_sha256=receipt['file_sha256'], reference_sha256=pair.array_hash(target),
                fixture_weights_loaded=0, project_model_calls=0)


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(sys.argv[1:] == ['fixture'] and pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(view.__file__) == VIEW_SHA,
                 'Only the bound fixture entry is active')
    prior_state = joint.read(SOURCE)
    pair.require(prior_state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == prior_state['current_sha256']
                 and not view.dual.attention.pending.RUN.exists(), 'Live v859 without an active continuation')
    pair.read_bound(prior_state['prior_stop'])
    states = {859: prior_state}
    for version in range(858, 832, -1):
        states[version] = med.bound_json(states[version + 1]['source_state'])
    info = pair.admission()
    pair.source_check(info)
    config = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
    pair.require(config['fm_transition_blend'] == config['fm_rotation_speed_limit_deg'] == config['fm_rotation_smoothing_strength'] == 0,
                 'No post-repair on E9 path')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, sampler='RK4', steps=50, arms=NEW_ARMS, baseline='reuse complete v845 right-history capture',
        fixture_cells=list(ARMS), first_window=WINDOW, total_model_field_cap=3*FIELDS, planned_compute_admitted=False,
        hypothesis='The dual model view improves held-target left later D3 and left wrist amplitude without regressing right later D3, right pose, right wrist amplitude, or the first seam maximum angle relative to the carried right-history control.',
        target_scope='Original opened 04000 only', costs_per_contrast=289, self_motion_fields=72,
        evaluation_scope='Fixed observed frames 0–29 and 40–59. Score first warm commit and disclose the artificial seam at 40 separately. No downstream rollout claim.',
        resource_limits=info['proposed_contract']['limits'], entry_ram_bytes=view.dual.attention.pending.entry_requirement(info),
        fixture_limit_seconds=FIXTURE_SECONDS, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Any owner/resource, digest, endpoint, timeout or field-budget failure. Keep STOP. No score before all complete captures.',
        recovery='Keep verified captures and spent field counts. No automatic retry or replacement of a completed arm.'))
    try:
        result = fixture(info, states, config)
        pair.require(time.monotonic() - started <= FIXTURE_SECONDS, 'Bounded fixture budget')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_TERMINAL_FIRST_WARM_WINDOW_FIXTURE', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, training_steps=0,
            transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
