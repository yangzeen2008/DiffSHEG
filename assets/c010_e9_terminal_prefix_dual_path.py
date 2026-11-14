"""Localize hard-history transport after restoring the explicit terminal frames."""
import os
import sys
import time

from assets import c010_e9_terminal_prefix_hard_state as previous


attention, pair, med, joint = previous.attention, previous.pair, previous.med, previous.joint
ROOT, CURRENT, TIMES = previous.ROOT, previous.CURRENT, previous.TIMES
SOURCE = previous.OUT / 'final_state.json'
SOURCE_SHA = '697d56a38ce1a57831548a28d532beaa093e6a8ce0f28e711b66843cfaa65da1'
OUT = ROOT / 'logs/c010_fm_e9_terminal_prefix_dual_path_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_PREFIX_DUAL_PATH_SUPPORT_SCREEN'
LIMIT_SECONDS = 60


def analyze(base_history, right_history, weights, background, reference, torch):
    f = torch.nn.functional
    block, sa = attention.BLOCK, attention.SA

    def linear(x, key):
        return f.linear(x, weights[key + '.weight'], weights[key + '.bias'])

    def norm(x, key):
        return f.layer_norm(x, (x.shape[-1],), weights[key + '.weight'], weights[key + '.bias'], 1e-5)

    phase, scale = background
    pos = torch.arange(34, dtype=torch.float64)[:, None]
    axes = torch.arange(141, dtype=torch.float64)[None, :]
    cond_axes = torch.arange(attention.INPUT_DIM - attention.D, dtype=torch.float64)[None, :]
    state = scale * (torch.sin(.23 * pos + .11 * axes + phase) + .3 * torch.cos(.17 * pos - .07 * axes))
    cond = scale * (torch.cos(.19 * pos + .13 * cond_axes + phase) + .2 * torch.sin(.41 * pos + .05 * cond_axes))
    pe = weights['PE.pe'][0, :34]
    base = torch.from_numpy(base_history.copy()).double()
    right = torch.from_numpy(right_history.copy()).double()
    early_only = torch.cat((right[:17], base[17:]))
    late_only = torch.cat((base[:17], right[17:]))

    def encode(pose):
        clean = state.new_zeros((34, 142))
        clean[:20, :141] = pose
        clean[:20, 141] = 1
        return linear(f.silu(linear(clean, 'prefix_context_embed.0')), 'prefix_context_embed.2')

    explicit_base, explicit_right, explicit_early = map(encode, (base, right, early_only))

    def readout(pose, explicit, t):
        hard = state.clone()
        hard[:20] = (1 - t) * pose + t * state[:20]
        h = linear(hard, 'joint_embed') + explicit + pe
        x = norm(torch.cat((h, cond), dim=-1), block + 'feat_proj.0')
        x = linear(f.silu(linear(x, block + 'feat_proj.1')), block + 'feat_proj.3') + h
        x = norm(x, sa + 'norm')
        q = f.softmax(linear(x[20:], sa + 'query').reshape(14, attention.HEADS, -1), dim=-1)
        k = f.softmax(linear(x, sa + 'key').reshape(34, attention.HEADS, -1), dim=0)
        v = linear(x, sa + 'value').reshape(34, attention.HEADS, -1)
        return torch.einsum('qhd,hdl->qhl', q, torch.einsum('thd,thl->hdl', k, v))

    rows = {}
    for t in TIMES:
        true_base = readout(base, explicit_base, t)
        factual = readout(right, explicit_right, t)
        hard_restored = readout(base, explicit_early, t)
        hard_full = readout(right, explicit_early, t)
        hard_early = readout(early_only, explicit_early, t)
        hard_late = readout(late_only, explicit_early, t)
        rows[str(t)] = {}
        for region, select in (('committed', slice(0, 10)), ('lookahead', slice(10, 14))):
            def energy(x):
                return float(x[select].square().sum((1, 2)).mean())

            total = energy(factual - true_base)
            conditional = energy(hard_full - hard_restored)
            full_residual = energy(hard_full - true_base) / total
            anchor = reference[str(t)][region]
            joint.support.require_close(total, anchor['full_gap'], 'v852 total contrast')
            joint.support.require_close(full_residual, anchor['late_restoration_relative_to_full'], 'v852 terminal restoration')
            early_delta = hard_early - hard_restored
            late_delta = hard_late - hard_restored
            interaction = energy(hard_full - hard_restored - early_delta - late_delta)
            if t == 1:
                pair.require(conditional == energy(early_delta) == energy(late_delta) == 0, 'Hard path off at t=1')
            else:
                pair.require(conditional > 0, 'Nondegenerate conditional hard path')
            keep_early = energy(early_delta) / conditional if conditional else None
            keep_late = energy(late_delta) / conditional if conditional else None
            rows[str(t)][region] = dict(conditional_hard_energy=conditional, conditional_hard_energy_relative_to_full=conditional / total,
                conditional_after_hard_late_restore=keep_early, conditional_after_hard_early_restore=keep_late,
                hard_band_interaction_relative_to_conditional=interaction / conditional if conditional else None,
                original_explicit_terminal_residual=full_residual,
                full_after_dual_terminal_restore=energy(hard_early - true_base) / total,
                full_after_hard_early_restore=energy(hard_late - true_base) / total,
                full_after_hard_all_restore=energy(hard_restored - true_base) / total)
    return rows


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(attention.__file__) == previous.prefix.support.ATTENTION_SHA,
                 'Bound v852 and original attention')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == state['current_sha256']
                 and not attention.pending.RUN.exists(), 'Live source with no active continuation')
    pair.read_bound(state['prior_stop'])
    ref = med.bound_json(state['result'])
    source = state
    for version in range(851, 844, -1):
        source = med.bound_json(source['source_state'])
        if version == 849:
            weight_ref = med.bound_json(source['result'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
        sample=pair.CASE, times=TIMES, backgrounds=attention.BACKGROUNDS, readouts=90, cpu_threads=1, limit_seconds=LIMIT_SECONDS,
        known_bands=[[0, 17], [17, 20]], conditional_explicit='terminal_restored',
        hypothesis='At each nonzero hard-path setting, restoring its terminal band leaves <=25% of the conditional hard response and beats early-band restoration in the committed region.',
        cost_checks=['full residual on commit and lookahead', 'early-band control', 'band interaction', 'hard endpoint fidelity untested'],
        stop='Failed binding, invariant or budget checkpoint. Retain claim and STOP.', recovery='Publish complete verified result only, no automatic retry.',
        quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))

    try:
        import numpy as np
        import torch

        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        pair.source_check(info)
        histories = previous.token.histories(info, source, np)
        checkpoint = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu', mmap=True, weights_only=False)
        pair.require((checkpoint['ep'], checkpoint['total_it']) == (9, 3010), 'Bound E9 checkpoint')
        weights = {}
        for name, shape in attention.SPECS.items():
            value = checkpoint['encoder']['encoder_ges.' + name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32
                         and pair.array_hash(value) == weight_ref['selected_tensor_sha256'][name], 'Bound E9 tensor')
            weights[name] = value.detach().to(dtype=torch.float64, copy=True)
        del value, checkpoint
        rows = {}
        for index, background in enumerate(attention.BACKGROUNDS):
            pair.require(time.monotonic() - started <= LIMIT_SECONDS, '60-second CPU analysis budget')
            key = str(index)
            rows[key] = analyze(histories['c00'], histories['c10'], weights, background, ref['backgrounds'][key], torch)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and not torch.cuda.is_initialized()
                     and torch.equal(rng, torch.get_rng_state()) and not any(
                         name.split('.')[0] in ('models', 'trainers') for name in sys.modules), 'Bounded CPU operator arithmetic')
        eligible = [row[str(t)]['committed'] for row in rows.values() for t in TIMES[1:]]
        passes = sum(row['conditional_after_hard_late_restore'] <= .25
                     and row['conditional_after_hard_late_restore'] < row['conditional_after_hard_early_restore'] for row in eligible)
        pair.save(OUT / 'result.json', dict(status='COMPLETE_TERMINAL_PREFIX_DUAL_PATH_SCREEN', backgrounds=rows,
            conditional_passes=passes, conditional_cells=len(eligible), anchors=60, readouts=90,
            seconds=round(time.monotonic() - started, 3), selected_tensor_bytes=weight_ref['selected_tensor_bytes'],
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
            naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
