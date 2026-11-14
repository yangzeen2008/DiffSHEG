"""Recover shared world-wrist D3 RMS targets from two open history scores."""

import itertools
import os
import time

from assets import c010_e9_full_history_next_target_cost as scores
from assets import c010_e9_right_history_wrist_amplitude as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '95a1a5cb6098dbf21cb310bce747df166d71c608affae5f909f3dd0040798c0c'
OUT = ROOT / 'logs/c010_fm_e9_right_history_world_wrist_d3_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WORLD_WRIST_D3_TARGET_BOUND'
LIMIT = 45
TOLERANCE = 2e-8
REGIONS = ('full', 'seam', 'interior')
BASE, OWN = prior.ENDPOINTS
RIGHT = 'right_history'


def target_intervals(baseline, own, baseline_cost, own_cost):
    intervals = set()
    for a, b in itertools.product((1, -1), repeat=2):
        lo = max(0., baseline + a*baseline_cost - TOLERANCE, own + b*own_cost - TOLERANCE)
        hi = min(baseline + a*baseline_cost + TOLERANCE, own + b*own_cost + TOLERANCE)
        if lo <= hi:
            intervals.add((lo, hi))
    pair.require(bool(intervals), 'Published absolute errors must admit a common target')
    return sorted(intervals)


def analyze(trajectories, stats, skeleton, published, metric, deps):
    np = deps['np']
    support = deps['support']('cold_start', 3)
    masks = {region: support['masks'][region].numpy() for region in REGIONS}
    counts = {region: int(mask.sum()) for region, mask in masks.items()}
    pair.require(counts == dict(full=57, seam=9, interior=48) and
                 np.array_equal(masks['full'], masks['seam'] | masks['interior']) and
                 not (masks['seam'] & masks['interior']).any(), 'Original partition of D3 endpoints')
    own = trajectories[OWN]
    pair.require(all(np.array_equal(motion[:30], own[:30]) and
                     np.array_equal(motion[:, 141:], own[:, 141:]) for motion in trajectories.values()),
                 'Shared first 30 frames and expression')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    predictions = {}
    for name, motion in trajectories.items():
        angles = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60,47,3)
        position = deps['fk'](angles, skeleton)[2][:, nodes]
        d3 = np.diff(position, n=3, axis=0) / metric.DT**3
        square = np.square(d3).sum(-1)
        predictions[name] = {region: np.sqrt(square[mask].mean(0)) for region, mask in masks.items()}

    rows = {}
    for index, (side, hand) in enumerate((('left', 'LeftHand'), ('right', 'RightHand'))):
        candidates = {}
        region_rows = {}
        for region in REGIONS:
            field = f'jerk_RMS_absolute_GT_error_m_s3/{region}/{hand}'
            cost_base = published['oracle_packet']['world_hand_errors'][field]
            cost_own = cost_base + published['costs']['history_propagation']['world_hand_errors/'+field]
            prediction = {name: float(p[region][index]) for name, p in predictions.items()}
            candidates[region] = target_intervals(prediction[BASE], prediction[OWN], cost_base, cost_own)
            region_rows[region] = dict(prediction_rms_m_s3=prediction, published_errors_m_s3={BASE:cost_base, OWN:cost_own})
        feasible = []
        for full, seam, interior in itertools.product(*(candidates[region] for region in REGIONS)):
            lo = (counts['seam']*seam[0]**2 + counts['interior']*interior[0]**2) / counts['full']
            hi = (counts['seam']*seam[1]**2 + counts['interior']*interior[1]**2) / counts['full']
            if lo <= full[1]**2 and full[0]**2 <= hi:
                feasible.append((full, seam, interior))
        pair.require(bool(feasible), 'Shared RMS targets must satisfy full and regional energy closure')
        for k, region in enumerate(REGIONS):
            row = region_rows[region]
            prediction = row['prediction_rms_m_s3']
            intervals = sorted({match[k] for match in feasible})
            row['target_intervals_m_s3'] = intervals
            row['target_intervals_before_closure_m_s3'] = candidates[region]
            right_error_lows = [max(lo-prediction[RIGHT], prediction[RIGHT]-hi, 0.) for lo, hi in intervals]
            right_error_highs = [max(abs(prediction[RIGHT]-lo), abs(prediction[RIGHT]-hi)) for lo, hi in intervals]
            row['right_absolute_error_bounds_m_s3'] = [min(right_error_lows), max(right_error_highs)]
            row['right_minus_endpoint_bounds_m_s3'] = {}
            for name in (BASE, OWN):
                bounds = [prior.error_difference_bounds(prediction[RIGHT], prediction[name], band) for band in intervals]
                row['right_minus_endpoint_bounds_m_s3'][name] = [min(v[0] for v in bounds), max(v[1] for v in bounds)]
        rows[side] = region_rows

    seam_deltas = {side: rows[side]['seam']['right_minus_endpoint_bounds_m_s3'][name]
                   for side, name in (('left', OWN), ('right', BASE))}
    return dict(rows=rows, support_counts=counts, face_exact=True, first_30_exact=True,
                seam_differences_m_s3=seam_deltas,
                hypothesis_supported=all(upper < -TOLERANCE for _, upper in seam_deltas.values()))


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v935 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_world_wrist_d3.py'),
        contract=state['contract'], case='04000/1234', regions=REGIONS, target_tolerance_m_s3=TOLERANCE,
        hypothesis='Both v934 angular seam gains retain their signs for world-wrist seam D3 RMS absolute target error.',
        controls='Three bound open predictions, same draws, original 57 D3 endpoints and shared published RMS target.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, target feasibility or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(20):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WORLD_WRIST_D3_TARGET_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
