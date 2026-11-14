"""Test temporal support by restoring clean history and recomputing both K and V."""
import math
import os
import sys
import time

from assets import c010_e9_history_value_support as support


attention = support.attention
pair, med, joint, token = support.pair, support.med, support.joint, support.token
ROOT = support.ROOT
OUT = ROOT / 'logs/c010_fm_e9_history_terminal_clean_prefix_LOCAL_20261112_v1'
SOURCE = support.OUT / 'final_state.json'
SOURCE_SHA = '5c1629fa8f3dab8137570a1e09d2c532c949d5e3e32911a502d4755ea6cd25ad'
CURRENT = ROOT / 'paper-workbench/C010_CURRENT.md'
UNIT = 'C010_FM_E9_HISTORY_TERMINAL_CLEAN_PREFIX_SCREEN'
SECONDS = 60
CELLS = ('c10', 'c01', 'c11')
ENERGIES = ('total_energy', 'commit_energy', 'lookahead_energy')


def compare(base, full, weights, background, torch, reference):
    early = full.copy()
    early[17:] = base[17:]
    late = full.copy()
    late[:17] = base[:17]
    forward = attention.run_control(
        dict(c00=base, c10=early, c01=late, c11=full), weights, *background, torch)
    reverse = attention.run_control(
        dict(c00=full, c10=early, c01=late, c11=base), weights, *background, torch)
    for metric in ENERGIES:
        joint.support.require_close(forward['c11'][metric], reference[metric], 'Reproduce v849 full contrast')
        joint.support.require_close(reverse['c11'][metric], reference[metric], 'Check contrast reversal')

    def compare_region(metric):
        total = forward['c11'][metric]
        early_only = forward['c10'][metric]
        late_only = forward['c01'][metric]
        early_restoration = reverse['c01'][metric]
        dot = (total + late_only - early_restoration) / 2
        return dict(full_energy=total, residual_after_late_restoration=early_only / total,
                    residual_after_early_restoration=late_only / total,
                    late_only_cosine_to_full=dot / math.sqrt(total * late_only))

    committed = compare_region('commit_energy')
    return dict(committed=committed, lookahead=compare_region('lookahead_energy'),
                forward=forward, reverse=reverse,
                passes=committed['residual_after_late_restoration'] <= .25
                and committed['residual_after_late_restoration'] < committed['residual_after_early_restoration'])


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA
                 and pair.file_hash(attention.__file__) == support.ATTENTION_SHA, 'Bound v850 and attention source')
    previous = joint.read(SOURCE)
    pair.require(previous['next_single_unit'] == UNIT and pair.file_hash(CURRENT) == previous['current_sha256'],
                 'Live v850 entry')
    pair.read_bound(previous['prior_stop'])
    pair.require(not attention.pending.RUN.exists(), 'No active continuation')
    v849 = med.bound_json(previous['source_state'])
    reference = med.bound_json(v849['result'])
    v848 = med.bound_json(v849['source_state'])
    v847 = med.bound_json(v848['source_state'])
    v846 = med.bound_json(v847['source_state'])
    v845 = med.bound_json(v846['source_state'])
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA,
              implementation_sha256=pair.file_hash(__file__), samples=['04000'], backgrounds=attention.BACKGROUNDS,
              contrast_cells=CELLS, one_cpu_thread=True, seconds_limit=SECONDS, projection_contrasts=54,
              primary_cell='c10', primary_region=[20, 30], early_band=[0, 17], late_band=[17, 20],
              hypothesis='Late restoration leaves <=25% of the full committed readout energy and beats early restoration in all three backgrounds.',
              quality_rows=0, optimizer_steps=0, full_model_calls=0, transfer_bytes=0,
              stop='On failed binding, invariant, or 60 s budget checkpoint. No retry or partial scoring.',
              recovery='Preserve claim and STOP. Resume publication only if result exists and verifies.'))

    def time_guard():
        pair.require(time.monotonic() - started <= SECONDS, '60-second CPU analysis budget')

    try:
        import numpy as np
        import torch

        torch.set_num_threads(1)
        rng = torch.get_rng_state()
        pair.source_check(info)
        histories = token.histories(info, v845, np)
        state = torch.load(str(pair.read_bound(info['source_inputs']['parent'])), map_location='cpu',
                           mmap=True, weights_only=False)
        pair.require((state['ep'], state['total_it']) == (9, 3010), 'Bound E9 checkpoint')
        weights = {}
        for name, shape in attention.SPECS.items():
            value = state['encoder']['encoder_ges.' + name]
            pair.require(tuple(value.shape) == shape and value.dtype == torch.float32
                         and pair.array_hash(value) == reference['selected_tensor_sha256'][name], 'Bound selected tensor')
            weights[name] = value.detach().to(dtype=torch.float64, copy=True)
        del value, state
        rows = {}
        for index, background in enumerate(attention.BACKGROUNDS):
            time_guard()
            key = str(index)
            rows[key] = {cell: compare(histories['c00'], histories[cell], weights, background, torch,
                                       reference['backgrounds'][key][cell]) for cell in CELLS}
        time_guard()
        pair.require(not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()) and not any(
            name.split('.')[0] in ('models', 'trainers') for name in sys.modules), 'CPU operator only with fixed RNG')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_TERMINAL_CLEAN_PREFIX_SCREEN', backgrounds=rows,
                  primary_supported=all(row['c10']['passes'] for row in rows.values()),
                  baseline_reproductions=9, projection_contrasts=54, selected_tensor_bytes=reference['selected_tensor_bytes'],
                  seconds=round(time.monotonic() - started, 3), quality_rows=0, full_model_calls=0, training_steps=0,
                  label_reads=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
