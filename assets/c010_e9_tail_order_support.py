"""Resolve v833 first-window D3 and amplitude contributions on CPU."""
import json
import math
import os
import sys
import time

from assets import c010_e9_tail_order_local as pair
from utils import c010_auxiliary_bundle_prepare_v1 as C


ROOT = pair.ROOT
SOURCE = ROOT / 'logs/c010_fm_e9_tail_order_score_recovery_LOCAL_20261112_v1'
STATE_SHA = 'aa732c0b1dc22b04093b1c27621f8e36954e04163f02b24601ccfd8f8cc7412d'
OUT = ROOT / 'logs/c010_fm_e9_tail_order_first_window_support_LOCAL_20261112_v1'
ENDPOINT_BINS = ((3, 10), (10, 20), (20, 23), (23, 30))
LAG_BINS = ((0, 1), (1, 4), (4, 7), (7, 10))
GROUPS = ('right_arm', 'mouth_jaw')


def require_close(actual, expected, description):
    pair.require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
                 f'{description}: {actual} != {expected}')


def d3_components(baseline, candidate, target, raw):
    import numpy as np

    reduce = lambda x: x.sum(-1).mean(-1) if raw == 'right_arm' else x.mean(-1)
    delta = candidate - baseline
    norm = reduce(delta.square())
    cross = 2 * reduce(baseline * delta)
    error_cross = 2 * reduce((baseline - target) * delta)
    return {key: np.asarray(value[0]) for key, value in dict(paired=norm, raw_cross=cross,
             raw_delta=norm+cross, gt_cross=error_cross, gt_delta=norm+error_cross).items()}


def by_endpoint(terms):
    import numpy as np

    result = {}
    for key, values in terms.items():
        pair.require(values.shape == (27,), 'Exact local D3 stencil count')
        absolute = float(np.abs(values).sum())
        result[key] = dict(per_endpoint=values.tolist(), total_mean=float(values.mean()),
                           bins={f'{lo}:{hi}': dict(contribution_to_full_mean=float(values[lo-3:hi-3].sum()/27),
                               absolute_mass_share=(float(np.abs(values[lo-3:hi-3]).sum()/absolute) if absolute else None))
                                 for lo, hi in ENDPOINT_BINS})
        require_close(sum(v['contribution_to_full_mean'] for v in result[key]['bins'].values()),
                      float(values.mean()), f'{key} endpoint partition')
    return result


def pair_energies(motion, group, start, ids, rotation_log):
    rotation, face = motion
    stop = start + 10
    if group == 'right_arm':
        value = rotation[:, start:stop, ids]
        matrix = rotation_log(value[:, :, None].transpose(-1, -2) @ value[:, None, :]).square().sum(-1).mean(-1)
    else:
        value = face[:, start:stop, ids]
        # Variance equals half the mean squared distance of all ordered pairs.
        matrix = (value[:, :, None] - value[:, None, :]).square().mean(-1) / 2
    return matrix[0].numpy()


def amplitude_delta(matrix, baseline, target):
    import numpy as np

    cand, base, truth = (math.sqrt(float(x.mean())) for x in (matrix, baseline, target))
    change = cand - base
    signed_cost = abs(cand-truth)-abs(base-truth)
    pair_delta = (matrix-baseline) / (100*(cand+base)) if cand+base else np.zeros_like(matrix)
    slope = signed_cost/change if change else 0.0
    lags = np.abs(np.arange(10)[:, None] - np.arange(10)[None, :])
    bins = {}
    for lo, hi in LAG_BINS:
        support = (lags >= lo) & (lags < hi)
        value = float(pair_delta[support].sum())
        bins[f'{lo}:{hi}'] = dict(ordered_pairs=int(support.sum()), amplitude_change=value, absolute_cost_change=slope*value)
    require_close(float(pair_delta.sum()), change, 'Amplitude pair closure')
    require_close(sum(row['absolute_cost_change'] for row in bins.values()), signed_cost, 'Amplitude cost closure')
    return dict(baseline=base, candidate=cand, target=truth, baseline_minus_target=base-truth,
                candidate_minus_target=cand-truth, amplitude_change=change, absolute_cost_change=signed_cost,
                lag_bins=bins, per_ordered_pair_amplitude_delta=pair_delta.tolist())


def main():
    started = time.monotonic()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    pair.require(pair.file_hash(SOURCE/'final_state.json') == STATE_SHA, 'Bound v833 final state')
    state = json.loads((SOURCE/'final_state.json').read_text('utf8'))
    pair.require(pair.file_hash(ROOT/'paper-workbench/C010_CURRENT.md') == state['current_sha256'], 'Current v833 state')
    barrier = pair.read_bound(state['new_capture_barrier'])
    scores = json.loads(pair.read_bound(state['metrics']).read_text('utf8'))
    info = pair.admission()
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(source_sha256=STATE_SHA, implementation_sha256=pair.file_hash(__file__),
              hypothesis='For the pose reversal, stencils fully inside [20,30) account for a majority of absolute right-arm raw D3 changes.',
              endpoint_bins=ENDPOINT_BINS, lag_bins=LAG_BINS, source_arms=pair.ARMS, groups=GROUPS,
              zero_model_calls=True, score_label_pack_loads=1, retry=False))
    import numpy as np
    from utils import c010_arm_screen_metrics as metric

    captures = pair.barrier(json.loads(barrier.read_text('utf8')), SOURCE, np)
    label = pair.read_bound(info['source_inputs']['loss_labels'])
    with np.load(label, allow_pickle=False) as package:
        target, stats = C._target({key: package[key] for key in package.files}, pair.CASE)
    deps = metric._dependencies()
    torch = deps['torch']
    gesture, face = deps['groups'](deps['names'])
    indices = dict(right_arm=gesture['right_arm'], mouth_jaw=face['mouth_jaw'])
    normalized = dict(mean_axis_angle=stats['aa_mean'].copy(), std_axis_angle=stats['aa_std'].copy(),
                      face_mean=stats['face_mean'].copy(), face_std=stats['face_std'].copy())
    motions, terms = {}, {}
    for arm, array in {**captures, 'target': target}.items():
        motion = deps['physical'](torch.from_numpy(array[None, :30].astype(np.float64, copy=True)), **normalized)
        motions[arm] = motion
        angles, faces = deps['temporal'](*motion, metric.DT)
        terms[arm] = dict(right_arm=angles[-1][:, :, indices['right_arm']], mouth_jaw=faces[-1][:, :, indices['mouth_jaw']])
    result = {}
    checks = 0
    for arm in pair.ARMS[1:]:
        result[arm] = {}
        paired = scores['paired'][arm]
        for group in GROUPS:
            family, quantity = ('gesture', 'gesture_pairwise_rms_radians') if group == 'right_arm' else ('face', 'face_temporal_std_coefficients')
            block = d3_components(terms['baseline'][group], terms[arm][group], terms['target'][group], group)
            key = f'{family}/{group}'
            require_close(float(block['paired'].mean()), paired['first_paired_d3'][key], 'Paired D3 v833')
            require_close(float(block['raw_delta'].mean()), scores['first_raw_d3'][arm][key]-scores['first_raw_d3']['baseline'][key], 'Raw D3 change v833')
            require_close(float(block['gt_delta'].mean()), paired['cost_deltas'][f'segment_errors/{family}_jerk/first_0:30/{group}'], 'GT D3 change v833')
            checks += 3
            amplitudes = {}
            for start in (0, 10, 20):
                span = f'{start}:{start+10}'
                matrices = [pair_energies(motions[name], group, start, indices[group], deps['rotation_log'])
                            for name in (arm, 'baseline', 'target')]
                row = amplitude_delta(*matrices)
                field = f'amplitude_absolute_error/block/{span}/{quantity}/{group}'
                for name in (arm, 'baseline'):
                    value = row['candidate_minus_target' if name == arm else 'baseline_minus_target']
                    require_close(abs(value), scores['packets'][name]['native173'][field], 'Original absolute amplitude error')
                    checks += 1
                require_close(row['absolute_cost_change'], paired['cost_deltas'][f'native173/{field}'], 'Original amplitude cost difference')
                checks += 1
                amplitudes[span] = row
            result[arm][group] = dict(d3=by_endpoint(block), amplitude=amplitudes)
    pair.require(not torch.cuda.is_initialized() and not any(name.split('.')[0] in ('models', 'trainers') for name in sys.modules),
                 'CPU-only original metric math')
    support = result['reverse_tail_pose']['right_arm']['d3']['raw_delta']['bins']['23:30']['absolute_mass_share']
    pair.save(OUT/'result.json', dict(status='COMPLETE_FIRST_WINDOW_SUPPORT', result=result, reproduction_checks=checks,
              hypothesis_supported=support > .5, seconds=time.monotonic()-started, model_calls=0, training_steps=0,
              historical_capture_reads=0, label_pack_loads=1, naturalness='UNKNOWN', coordination='UNKNOWN'))


if __name__ == '__main__':
    main()
