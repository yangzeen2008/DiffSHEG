"""Exercise the v905 feedback coordinates through the original RK4 interface."""
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

from assets import c010_e9_history_prefix_path_isolation as interface
from assets import c010_e9_larm_commit_feedback_admission as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '5d2caf049b060df0cd6750d27cfb86585b8677febff105ac8cc9d889fa83507b'
OUT = ROOT / 'logs/c010_fm_e9_larm_feedback_cpu_isolation_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_FROZEN_FIELD_CPU_ISOLATION'
LIMIT = 60


def prefixes(factual, baseline, stats, plan, deps):
    np, rotation = deps['np'], deps['Rotation']
    mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                         allow_pickle=False).reshape(141) for row in stats]
    scale = np.maximum(std, .01)
    axis = np.asarray(plan['frozen_axis'])
    start = 3*deps['names'].index('LArm')
    channels = slice(start, start+3)
    relative = prior.axis_source.relative_logs(baseline, factual, mean, std, deps)
    residual = relative - (relative@axis)[:, None]*axis
    base = rotation.from_rotvec(baseline[30:33, channels].astype(np.float64)*scale[channels]+mean[channels])
    native = factual[20:40].copy()
    changed = native.copy()
    changed[10:13, channels] = ((base*rotation.from_rotvec(residual)).as_rotvec()-mean[channels])/scale[channels]
    diff = np.argwhere(changed != native)
    expected = {(i, j) for i in plan['changed_prefix_indices'] for j in plan['changed_channels']}
    pair.require(set(map(tuple, diff.tolist())) == expected and len(expected) == 9
                 and pair.array_hash(native) == plan['native_prefix_sha256'] and pair.array_hash(changed) == plan['changed_prefix_sha256']
                 and pair.array_hash(factual[:40]) == plan['common_saved_sha256']
                 and pair.array_hash(factual[40:50]) == plan['native_commit_sha256'], 'Exact v905 prefix and commit identities')
    return native, changed, channels


def exercise(sampler, native, changed, channels, factual, torch, np):
    shape, known, pose, commit = interface.SHAPE, interface.KNOWN, interface.POSE, interface.COMMIT
    mask = torch.zeros(shape, dtype=torch.bool)
    mask[:, :known] = True
    hard = []
    for prefix in (native, changed):
        tensor = torch.zeros(shape, dtype=torch.float32)
        tensor[0, :known] = torch.from_numpy(prefix)
        hard.append(tensor)
    changed_slots = hard[0] != hard[1]
    initial = torch.linspace(-.6, .4, hard[0].numel()).reshape(shape)
    noise = torch.linspace(.55, -.45, hard[0].numel()).reshape(shape)
    times = interface.scheduled_times(sampler.sample_steps, torch)
    marker = object()
    kwargs = dict(y=None, marker=marker)

    def run(hard_index, explicit_index, wrapped):
        gt, explicit = hard[hard_index], hard[explicit_index]
        condition = dict(gt=gt, outpainting_mask=mask)
        draws, trace = [], []

        def draw_a(*dims, device):
            pair.require(dims == shape and torch.device(device).type == 'cpu' and draws == [], 'Synthetic common A')
            draws.append('A')
            return initial.clone()

        def draw_b(template):
            pair.require(template is gt and draws == ['A'], 'Synthetic common B')
            draws.append('B')
            return noise.clone()

        def field(x, *, timesteps, y, marker):
            t = times[len(trace)]
            pair.require(marker is kwargs['marker'] and torch.equal(timesteps, torch.full((1,), t)*1000.)
                         and torch.equal(y['gt'], explicit) and torch.equal(y['outpainting_mask'], mask)
                         and torch.equal(x[mask], ((1-t)*gt+t*noise)[mask]), 'Exact known path per stage')
            trace.append((x.clone(), y['gt'].clone()))
            velocity = .07*x
            velocity[:, 20:23, channels] += .05*explicit[:, 10:13, channels]+.03*x[:, 10:13, channels]
            return velocity

        with patch.object(torch, 'randn', draw_a), patch.object(torch, 'randn_like', draw_b):
            if wrapped:
                output = interface.sample_paths(sampler, field, hard_condition=condition, explicit_pose=explicit[:, :known, :pose],
                                                model_kwargs=kwargs, device='cpu')
            else:
                output = sampler.sample_with_inpaint(field, shape, kwargs, condition, False, 'cpu')
        pair.require(draws == ['A', 'B'] and len(trace) == 200 and torch.equal(output[mask], gt[mask])
                     and torch.isfinite(output).all().item(), 'Exact synthetic draw, field count and hard endpoint')
        saved = np.concatenate((factual[:40], output[0, commit].numpy()))
        pair.require(saved.shape == (50, 192) and np.array_equal(saved[:40], factual[:40]), 'Committed output independent of hard prefix')
        return output, trace, saved

    native_cells = [run(k, k, False) for k in (0, 1)]
    cells = {(i, j): run(i, j, True) for i in (0, 1) for j in (0, 1)}
    for k, (output, trace, saved) in enumerate(native_cells):
        ref = cells[k, k]
        pair.require(torch.equal(output, ref[0]) and np.array_equal(saved, ref[2])
                     and all(torch.equal(a, b) for m, n in zip(trace, ref[1]) for a, b in zip(m, n)), 'Wrapped/native diagonal parity')
    base_out, base_trace, base_saved = cells[0, 0]
    commit_mask = torch.zeros_like(mask)
    commit_mask[:, 20:23, channels] = True
    rows = {}
    for (i, j), (output, trace, saved) in cells.items():
        for stage, ((x0, y0), (x, y)) in enumerate(zip(base_trace, trace)):
            expected_hard = changed_slots[mask] if i and stage > 0 else torch.zeros_like(changed_slots[mask])
            expected_explicit = changed_slots if j else torch.zeros_like(changed_slots)
            pair.require(torch.equal((x != x0)[mask], expected_hard) and torch.equal(y != y0, expected_explicit), 'Exact treatment support')
        diff = output != base_out
        pair.require(not diff[:, known:][~commit_mask[:, known:]].any().item()
                     and bool(diff[:, commit].any()) == bool(i or j) and np.array_equal(saved[:40], base_saved[:40]),
                     'Synthetic free response, exact saved prefix and uncommitted tail isolation')
        rows[f'{i}{j}'] = dict(synthetic_commit_changed_values=int(diff[:, commit].sum()),
            synthetic_commit_max_abs_delta=float((output[:, commit]-base_out[:, commit]).abs().max()),
            hard_endpoint_changed_values=int(diff[:, :known].sum()), saved_sha256=pair.array_hash(saved))
    return dict(cells=rows, synthetic_field_calls=6*len(times), checked_factorial_stages=4*len(times), native_diagonals=2)


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v905')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, synthetic_cells=6, rk4_steps=50, synthetic_field_cap=1200,
        hypothesis='All nine bound edits arrive through the explicit path at the first call and through the hard path from the second stage, with fixed saved prefix and synthetic next-commit response under either path.',
        controls=['two native synthetic diagonals', 'hard history by explicit history factorial'],
        costs=['path and mask parity', 'no changes outside saved synthetic support', 'original physical costs inherited'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, weights_loaded=0, label_reads=0, training_steps=0,
        transfer_bytes=0, stop='Binding, draw, stage, commit or time failure. Preserve STOP.'))
    try:
        for key in prior.INHERITED:
            pair.read_bound(state[key])
        states = {905: state}
        for version in range(904, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        from models.flow_matching import FlowMatching

        info = pair.admission()
        pair.source_check(info)
        cfg = json.loads(pair.read_bound(info['source_inputs']['original_config']).read_text('utf8'))
        pair.require(cfg['fm_solver'] == 'rk4' and cfg['fm_sample_steps'] == 50 and cfg['fm_prefix_condition']
                     and cfg['fm_transition_blend'] == cfg['fm_rotation_speed_limit_deg'] == cfg['fm_rotation_smoothing_strength'] == 0,
                     'Bound solver contract')
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        plan = med.bound_json(state['result'])
        pair.require(receipt['draws'][1] == plan['design']['draws'], 'Original draw digests held as provenance')
        stats = med.bound_json(states[845]['partial_target_free'])['stats']
        native, changed, channels = prefixes(factual, baseline, stats, plan['design'], deps)
        before = torch.get_rng_state()
        sampler = FlowMatching(SimpleNamespace(**dict(cfg, device='cpu', mean_pose_path=None)))
        result = exercise(sampler, native, changed, channels, factual, torch, np)
        pair.require(torch.equal(before, torch.get_rng_state()) and not torch.cuda.is_initialized() and time.monotonic()-started <= LIMIT,
                     'No CPU RNG drift, CUDA or overrun')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_FROZEN_FIELD_CPU_ISOLATION', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            weights_loaded=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
