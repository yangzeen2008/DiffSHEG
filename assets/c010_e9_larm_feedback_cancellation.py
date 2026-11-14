"""Attribute the v908 weak attention response error to three arithmetic stages."""
import math
import os
from pathlib import Path
import time

from assets import c010_e9_larm_feedback_fp32 as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
attention = prior.prior
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '0152f912282f55b7bce68ad90c734433a33225f160f39576d79f755dc21e18ff'
OUT = prior.ROOT / 'logs/c010_fm_e9_larm_feedback_cancellation_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FEEDBACK_ATTENTION_CANCELLATION_AUDIT'
TIME_LIMIT = 60


def trace_operator():
    source = Path(attention.__file__).read_text(encoding='utf8')
    anchor = '            delta[cell] = total\n'
    pair.require(source.count(anchor) == 1, 'Unique bound trace anchor')
    source = source.replace(anchor, anchor +
        '            if t == 0.5 and cell in ((0, 0), (1, 0)):\n'
        "                trace[('operands', cell)] = (q0[20:], k1, v1, q, k)\n")
    run = prior.operator(source)
    run.__globals__['TIMES'] = (0.5,)
    return run


def compare(run, prefixes, slots, weights, reference, torch):
    def readout(q, k, v):
        return torch.einsum('qhd,hdl->qhl', q, torch.einsum('thd,thl->hdl', k, v))

    def promoted(cell, recompute_softmax):
        raw_q, raw_k, v, q, k = cell
        if recompute_softmax:
            return raw_q.double().softmax(-1), raw_k.double().softmax(0), v.double()
        return q.double(), k.double(), v.double()

    def difference(base, edited):
        return readout(*edited) - readout(*base)

    rows = {}
    weights64 = {name: value.double() for name, value in weights.items()}
    for index, background in enumerate(attention.attention.BACKGROUNDS):
        ref_trace, native_trace = {}, {}
        run(prefixes, slots, weights64, background, torch, torch.float64, ref_trace)
        run(prefixes, slots, weights, background, torch, torch.float32, native_trace)
        expected = ref_trace[0.5, (1, 0)]
        observed = native_trace[0.5, (1, 0)]
        pair.require(not ref_trace[0.5, (0, 0)].count_nonzero().item() and
                     not native_trace[0.5, (0, 0)].count_nonzero().item(), 'Exact null')
        a, b = (native_trace['operands', cell] for cell in ((0, 0), (1, 0)))
        projection = difference(promoted(a, True), promoted(b, True))
        base, edited = promoted(a, False), promoted(b, False)
        normalized = difference(base, edited)
        q, k, v = base
        dk, dv = edited[1] - k, edited[2] - v
        differential = readout(q, dk, v) + readout(q, k, dv) + readout(q, dk, dv)
        pair.require(torch.allclose(differential, normalized, rtol=0, atol=1e-12), 'Differential identity')
        native_absolute_a = readout(a[3], a[4], a[2]).double()
        native_absolute_b = readout(b[3], b[4], b[2]).double()
        native_outputs_difference = native_absolute_b - native_absolute_a
        increments = dict(projection=projection - expected, normalization=normalized - projection,
                          contraction=native_outputs_difference - normalized,
                          subtraction=observed - native_outputs_difference)
        pair.require(torch.allclose(sum(increments.values()), observed - expected, rtol=0, atol=1e-15), 'Error closure')
        row = {}
        for region, section in (('commit', slice(0, 10)), ('lookahead', slice(10, 14))):
            def norm(value):
                return float(value[section].norm())

            scale = norm(expected)
            relative = norm(observed - expected) / scale
            past = reference[str(index)]['diagnostics'][f'0.5_10_{region}']
            pair.require(math.isclose(scale, past['expected_norm'], rel_tol=1e-8) and
                         math.isclose(relative, past['relative_vector_error'], rel_tol=1e-8), 'Exact v908 condition parity')
            stage = {name: norm(value) / scale for name, value in increments.items()}
            promoted_error = norm(differential - expected) / scale
            row[region] = dict(response_norm=scale, stage_relative_norm=stage, native_relative_error=relative,
                               promoted_relative_error=promoted_error,
                               error_reduction=1-promoted_error/relative,
                               contraction_dominates=stage['contraction'] > max(stage[name] for name in
                                                                             ('projection', 'normalization', 'subtraction')))
        rows[str(index)] = row
    checks = dict(commit_contraction_dominates=all(row['commit']['contraction_dominates'] for row in rows.values()),
                  commit_promoted_reduces_error_by_25_percent=all(row['commit']['error_reduction'] >= 0.25 for row in rows.values()))
    return dict(rows=rows, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v908')
    state = joint.read(SOURCE)
    source = med.bound_json(state['source_state'])
    pair.require(pair.file_hash(prior.CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(prior.__file__) == med.bound_json(state['claim'])['implementation_sha256'] and
                 pair.file_hash(attention.__file__) == med.bound_json(source['claim'])['implementation_sha256'], 'Bound operators')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, window=2, time=0.5, backgrounds=attention.attention.BACKGROUNDS,
        hypothesis='In each commit region, contraction error exceeds each other stage and promoted differential reduces total error by at least 25%.',
        controls='Frozen v908 FP64 and FP32 parity for hard-only versus no edit, fixed query and conditions, same nine edited values.',
        costs=['commit and lookahead vector error, incremental error norms, differential identity', 'motion costs remain those of prior evidence'],
        cpu_threads=1, limit_seconds=TIME_LIMIT, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
        stop='Binding, numerical identity, or time failure. Preserve exclusive claim and STOP.'))
    try:
        for key in (*attention.fixture.prior.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        states = {908: state, 907: source}
        for version in range(906, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        pair.source_check(info)
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                  med.current_run.factorial.OUT, states[837]['generation'], np)
        plan = med.bound_json(states[905]['result'])['design']
        pair.require(plan['draws'] == receipt['draws'][1], 'Bound next-window draw provenance')
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        native, changed, _ = attention.fixture.prefixes(factual, baseline, med.bound_json(states[845]['partial_target_free'])['stats'], plan, deps)
        hashes = med.bound_json(states[849]['result'])['selected_tensor_sha256']
        ckpt = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu', mmap=True, weights_only=False)
        pair.require((ckpt['ep'], ckpt['total_it']) == (9, 3010), 'Exact E9 parent')
        weights = {}
        for name, shape in attention.attention.SPECS.items():
            value = ckpt['encoder']['encoder_ges.'+name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32 and pair.array_hash(value) == hashes[name],
                         'Bound v849 tensor '+name)
            weights[name] = value.detach().clone()
        del value, ckpt
        result = compare(trace_operator(), (native, changed), plan['changed_prefix_indices'], weights,
                         med.bound_json(state['result'])['rows'], torch)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= TIME_LIMIT and torch.equal(rng, torch.get_rng_state()) and not torch.cuda.is_initialized(), 'Bounded CPU arithmetic')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FEEDBACK_ATTENTION_CANCELLATION_AUDIT', **result,
            seconds=round(elapsed, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
