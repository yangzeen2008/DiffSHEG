"""Hold the hard path within pairs while restoring the explicit E9 prefix."""
import os
import sys
import time

from assets import c010_e9_history_terminal_clean_prefix as prefix


attention = prefix.attention
pair, med, joint, token = prefix.pair, prefix.med, prefix.joint, prefix.token
ROOT, CURRENT = prefix.ROOT, prefix.CURRENT
SOURCE = prefix.OUT / 'final_state.json'
SOURCE_SHA = 'cfe0d2cba34f6656ef1b606a90b2b4459e0d5d273f46a44f8c6593920e05c862'
OUT = ROOT / 'logs/c010_fm_e9_terminal_prefix_hard_state_LOCAL_20261112_v1'
UNIT = 'C010_FM_E9_TERMINAL_PREFIX_HARD_STATE_SCREEN'
TIMES = (1., .75, .5, .25, 0.)
LIMIT_SECONDS = 60


def analyze(baseline, right, weights, background, torch, reference):
    functional = torch.nn.functional
    block, sa = attention.BLOCK, attention.SA

    def linear(x, key):
        return functional.linear(x, weights[key + '.weight'], weights[key + '.bias'])

    def norm(x, key):
        return functional.layer_norm(x, (x.shape[-1],), weights[key + '.weight'], weights[key + '.bias'], 1e-5)

    phase, scale = background
    positions = torch.arange(34, dtype=torch.float64)[:, None]
    axes = torch.arange(141, dtype=torch.float64)[None, :]
    cond_axes = torch.arange(attention.INPUT_DIM - attention.D, dtype=torch.float64)[None, :]
    state = scale * (torch.sin(.23 * positions + .11 * axes + phase) + .3 * torch.cos(.17 * positions - .07 * axes))
    cond = scale * (torch.cos(.19 * positions + .13 * cond_axes + phase) + .2 * torch.sin(.41 * positions + .05 * cond_axes))
    position_encoding = weights['PE.pe'][0, :34]
    base = torch.from_numpy(baseline.copy()).double()
    changed = torch.from_numpy(right.copy()).double()
    early = torch.cat((base[:17], changed[17:]))
    late = torch.cat((changed[:17], base[17:]))

    def explicit(pose):
        clean = state.new_zeros((34, 142))
        clean[:20, :141] = pose
        clean[:20, 141] = 1
        return linear(functional.silu(linear(clean, 'prefix_context_embed.0')), 'prefix_context_embed.2')

    clean_base, clean_right, clean_early, clean_late = map(explicit, (base, changed, early, late))

    def readout(hard, clean):
        h = linear(hard, 'joint_embed') + clean + position_encoding
        x = norm(torch.cat((h, cond), dim=-1), block + 'feat_proj.0')
        x = linear(functional.silu(linear(x, block + 'feat_proj.1')), block + 'feat_proj.3') + h
        x = norm(x, sa + 'norm')
        q = functional.softmax(linear(x[20:], sa + 'query').reshape(14, attention.HEADS, -1), dim=-1)
        k = functional.softmax(linear(x, sa + 'key').reshape(34, attention.HEADS, -1), dim=0)
        v = linear(x, sa + 'value').reshape(34, attention.HEADS, -1)
        return torch.einsum('qhd,hdl->qhl', q, torch.einsum('thd,thl->hdl', k, v))

    def summarize(values, selection):
        true_base, both, all_restored, early_restored, late_restored = (value[selection] for value in values)
        energy = lambda x: float(x.square().sum((1, 2)).mean())
        explicit_gap = energy(both - all_restored)
        full_gap = energy(both - true_base)
        explicit_early = energy(early_restored - all_restored) / explicit_gap
        explicit_late = energy(late_restored - all_restored) / explicit_gap
        return dict(full_gap=full_gap, explicit_gap_given_right_hard=explicit_gap,
                    hard_only_relative_to_full=energy(all_restored - true_base) / full_gap,
                    early_restoration_relative_to_explicit=explicit_early,
                    late_restoration_relative_to_explicit=explicit_late,
                    early_restoration_relative_to_full=energy(early_restored - true_base) / full_gap,
                    late_restoration_relative_to_full=energy(late_restored - true_base) / full_gap,
                    temporal_support_pass=explicit_late <= .25 and explicit_late < explicit_early)

    result = {}
    for t in TIMES:
        hard_base = state.clone()
        hard_right = state.clone()
        hard_base[:20] = (1 - t) * base + t * state[:20]
        hard_right[:20] = (1 - t) * changed + t * state[:20]
        pair.require(torch.equal(hard_base[20:], hard_right[20:]) and torch.allclose(
            hard_right[:20] - hard_base[:20], (1 - t) * (changed - base), atol=1e-13, rtol=1e-11), 'Matched hard-state paths')
        values = (readout(hard_base, clean_base), readout(hard_right, clean_right), readout(hard_right, clean_base),
                  readout(hard_right, clean_early), readout(hard_right, clean_late))
        result[str(t)] = dict(committed=summarize(values, slice(0, 10)), lookahead=summarize(values, slice(10, 14)))
    for region in ('committed', 'lookahead'):
        row = result['1.0'][region]
        old = reference[region]
        for actual, expected in (('full_gap', 'full_energy'),
                                 ('early_restoration_relative_to_explicit', 'residual_after_early_restoration'),
                                 ('late_restoration_relative_to_explicit', 'residual_after_late_restoration')):
            joint.support.require_close(row[actual], old[expected], 'Reproduce the v851 t=1 anchor')
        pair.require(row['hard_only_relative_to_full'] == 0, 'Matched t=1 hard state')
    return result


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA
                 and pair.file_hash(attention.__file__) == prefix.support.ATTENTION_SHA, 'Frozen source')
    previous = joint.read(SOURCE)
    pair.require(previous['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == previous['current_sha256']
                 and not attention.pending.RUN.exists(), 'Live v851 with no active run')
    pair.read_bound(previous['prior_stop'])
    ref = med.bound_json(previous['result'])
    v850 = med.bound_json(previous['source_state'])
    v849 = med.bound_json(v850['source_state'])
    v848 = med.bound_json(v849['source_state'])
    v847 = med.bound_json(v848['source_state'])
    v846 = med.bound_json(v847['source_state'])
    v845 = med.bound_json(v846['source_state'])
    weights_ref = med.bound_json(v849['result'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, implementation_sha256=pair.file_hash(__file__),
              case=pair.CASE, times=TIMES, backgrounds=attention.BACKGROUNDS, one_cpu_thread=True,
              seconds_limit=LIMIT_SECONDS, readouts=75, explicit_bands=[[0, 17], [17, 20]],
              controls=['complete_baseline', 'both_changed', 'explicit_fully_restored', 'early_restored', 'late_restored'],
              hypothesis='At every time and background, late restoration retains <=25% of the explicit contrast and beats early restoration. Test the same 25% threshold separately against the full contrast.',
              quality_rows=0, training_steps=0, full_model_calls=0, label_reads=0, transfer_bytes=0,
              stop='Stop at failed binding, invariant or 60 s budget check. Preserve claim and STOP.',
              recovery='Publish only a complete verified result. No automatic retry or partial scoring.'))

    def budget_guard():
        pair.require(time.monotonic() - started <= LIMIT_SECONDS, '60-second CPU analysis budget')

    try:
        import numpy as np
        import torch

        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        pair.source_check(info)
        histories = token.histories(info, v845, np)
        state = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu', mmap=True, weights_only=False)
        pair.require((state['ep'], state['total_it']) == (9, 3010), 'Bound E9 checkpoint')
        weights = {}
        for name, shape in attention.SPECS.items():
            value = state['encoder']['encoder_ges.' + name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32
                         and pair.array_hash(value) == weights_ref['selected_tensor_sha256'][name], 'Bound E9 tensor')
            weights[name] = value.detach().to(dtype=torch.float64, copy=True)
        del value, state
        rows = {}
        for index, background in enumerate(attention.BACKGROUNDS):
            budget_guard()
            key = str(index)
            rows[key] = analyze(histories['c00'], histories['c10'], weights, background, torch, ref['backgrounds'][key]['c10'])
        budget_guard()
        pair.require(not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()) and not any(
            name.split('.')[0] in ('models', 'trainers') for name in sys.modules), 'CPU operator arithmetic only')
        commit = [value['committed'] for row in rows.values() for value in row.values()]
        pair.save(OUT / 'result.json', dict(status='COMPLETE_TERMINAL_PREFIX_HARD_STATE_SCREEN', backgrounds=rows,
                  explicit_passes=sum(row['temporal_support_pass'] for row in commit),
                  full_passes=sum(row['late_restoration_relative_to_full'] <= .25 for row in commit),
                  readouts=75, anchor_checks=18, selected_tensor_bytes=weights_ref['selected_tensor_bytes'],
                  seconds=round(time.monotonic() - started, 3), quality_rows=0, full_model_calls=0,
                  training_steps=0, label_reads=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
