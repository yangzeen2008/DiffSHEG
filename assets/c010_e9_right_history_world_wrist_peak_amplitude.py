"""Check the maximum pairwise wrist amplitude in three open history captures."""

import os
import time

from assets import c010_e9_right_history_world_wrist_later_seams as prior
from assets import c010_e9_right_history_world_wrist_d3 as target
from assets import c010_e9_right_history_wrist_amplitude as rms_amplitude


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission, scores = prior.admission, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, SPANS = prior.LIMIT, rms_amplitude.SPANS
TOLERANCE = rms_amplitude.TOLERANCE
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'aa5763e4034daee09d50e9fb920deaa346b72ec095c2f3ea6ad5eac664b3557a'
OUT = ROOT / 'logs/c010_fm_e9_right_history_world_wrist_peak_amplitude_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WORLD_WRIST_PEAK_AMPLITUDE'


def absolute_range(value, intervals):
    lower = min(max(lo-value, value-hi, 0.) for lo,hi in intervals)
    upper = max(max(abs(value-lo),abs(value-hi)) for lo,hi in intervals)
    return [lower,upper]


def analyze(trajectories, stats, skeleton, published, rms, deps):
    np = deps['np']
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand','RHand')]
    positions = {}
    for name, motion in trajectories.items():
        angles = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[name] = deps['fk'](angles,skeleton)[2][:,nodes]
    rows = {}
    for start, stop in SPANS:
        span = f'{start}:{stop}'
        i,j = np.triu_indices(stop-start,1)
        distances = {name:np.linalg.norm(p[start+i]-p[start+j],axis=-1)*100 for name,p in positions.items()}
        rows[span] = {}
        for hand, (side, canonical) in enumerate((('left','LeftHand'),('right','RightHand'))):
            anchor = rms['rows'][span][side]
            pair.require(len(i) == anchor['pair_count'] and all(
                abs(np.sqrt(np.square(d[:,hand]).mean())-anchor['predictions_cm'][name]) <= TOLERANCE
                for name,d in distances.items()), 'v935 RMS parity on identical pair support')
            peaks = {name:float(d[:,hand].max()) for name,d in distances.items()}
            peak_frames = {name:[int(start+i[np.argmax(d[:,hand])]),int(start+j[np.argmax(d[:,hand])])]
                           for name,d in distances.items()}
            key = f'max_pairwise_absolute_GT_error_cm/{span}/{canonical}'
            baseline_cost = published['oracle_packet']['world_hand_errors'][key]
            own_cost = baseline_cost + published['costs']['history_propagation']['world_hand_errors/'+key]
            candidates = target.target_intervals(peaks[BASE],peaks[OWN],baseline_cost,own_cost)
            # A trajectory's peak displacement cannot be smaller than its RMS displacement.
            rms_floor = anchor['target_interval_cm'][0]
            intervals = [(max(lo,rms_floor),hi) for lo,hi in candidates if hi >= rms_floor]
            pair.require(bool(intervals), 'Published peak and RMS constraints admit a common target')
            deltas = {}
            for name in (BASE,OWN):
                bounds = [rms_amplitude.error_difference_bounds(peaks[RIGHT],peaks[name],interval)
                          for interval in intervals]
                deltas[name] = [min(lo for lo,_ in bounds),max(hi for _,hi in bounds)]
            rows[span][side] = dict(target_intervals_cm=intervals, peaks_cm=peaks, peak_frames=peak_frames,
                errors_cm={name:absolute_range(value,intervals) for name,value in peaks.items()},
                right_minus_endpoint_bounds_cm=deltas,
                signs={name:'lower' if hi < -TOLERANCE else 'higher' if lo > TOLERANCE else 'unresolved'
                       for name,(lo,hi) in deltas.items()})
    next_right = rows['40:50']['right']
    pair.require(all(lo > TOLERANCE for lo,_ in rms['rows']['40:50']['right']['right_minus_endpoint_bounds_cm'].values()),
                 'v935 next-window right RMS worsening against both controls')
    return dict(rows=rows, face_exact=True, first_30_exact=True,
                hypothesis_supported=all(sign == 'higher' for sign in next_right['signs'].values()),
                scope='Peak target intervals per support constrained by both published absolute costs and known RMS floor.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v941 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_world_wrist_peak_amplitude.py'),
        contract=state['contract'], case='04000/1234', spans=SPANS, tolerance_cm=TOLERANCE,
        hypothesis='The v935 right-wrist next-window RMS amplitude worsening also occurs in maximum pairwise amplitude against both full endpoints.',
        controls='Three open predictions, same draws, original unordered frame pairs and v839 endpoint amplitude costs.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        v940 = med.bound_json(state['source_state'])
        v939 = med.bound_json(v940['source_state'])
        v938 = med.bound_json(v939['source_state'])
        v937 = med.bound_json(v938['source_state'])
        v936 = med.bound_json(v937['source_state'])
        v935 = med.bound_json(v936['source_state'])
        rms = med.bound_json(v935['result'])
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(26):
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
        result = analyze(trajectories, stats, skeleton, published, rms, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WORLD_WRIST_PEAK_AMPLITUDE', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
