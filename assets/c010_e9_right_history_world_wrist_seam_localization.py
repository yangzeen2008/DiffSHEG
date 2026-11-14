"""Localize world-wrist D3 error changes under the shared seam target norm."""

import os
import time

from assets import c010_e9_right_history_world_wrist_d3_vector as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission, scores = prior.admission, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT = prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_endpoint_mixture_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '73c7b3b80f1d738381db28bb0cbee1aef78435ac8285d628b24c193533f1b8e5'
OUT = ROOT / 'logs/c010_fm_e9_right_history_world_wrist_seam_localization_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WORLD_WRIST_SEAM_LOCALIZATION'
BANDS = {'first': (30,31,32), 'later': (40,41,42,50,51,52)}


def compare(right, control, target_radius, np):
    delta = right-control
    count = len(right)
    center = float((np.square(right).sum()-np.square(control).sum())/count)
    distance = float(np.linalg.norm(delta))
    pair.require(distance > 0, 'Distinct predictions on support')
    half = 2*target_radius*distance/count
    witnesses = []
    for sign in (1.,-1.):
        witness = sign*target_radius*delta/distance
        pair.require(np.isclose(np.linalg.norm(witness),target_radius,rtol=1e-12,atol=1e-9), 'Target norm witness')
        witnesses.append(float((np.square(right-witness).sum()-np.square(control-witness).sum())/count))
    lower, upper = center-half, center+half
    pair.require(np.allclose(witnesses,[lower,upper],rtol=1e-12,atol=1e-8), 'Witness reproduces bound')
    return dict(bounds=[lower,upper], center=center, direction_half_width=half, witness=witnesses,
                prediction_difference_l2=distance, endpoints=count,
                sign='lower' if upper < 0 else 'higher' if lower > 0 else 'unresolved')


def analyze(trajectories, stats, skeleton, target, previous, metric, deps):
    np = deps['np']
    support = deps['support']('cold_start', 3)
    mask = support['masks']['seam'].numpy()
    endpoints = support['endpoints'].numpy()[mask]
    pair.require(endpoints.tolist() == [x for band in BANDS.values() for x in band], 'Original seam support')
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand','RHand')]
    d3 = {}
    for name, motion in trajectories.items():
        angles = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        position = deps['fk'](angles,skeleton)[2][:,nodes]
        d3[name] = (np.diff(position,n=3,axis=0)/metric.DT**3)[mask]
    rows = {}
    for i, side in enumerate(('left','right')):
        anchor = target['rows'][side]['seam']
        interval, = anchor['target_intervals_m_s3']
        radius = interval[1]*np.sqrt(len(endpoints))
        rows[side] = {}
        for name in (BASE, OWN, RIGHT):
            rms = np.linalg.norm(d3[name][:,i])/np.sqrt(len(endpoints))
            pair.require(abs(rms-anchor['prediction_rms_m_s3'][name]) <= prior.prior.TOLERANCE, 'v936 seam RMS parity')
        for name in (BASE, OWN):
            r, c = d3[RIGHT][:,i], d3[name][:,i]
            full = compare(r,c,radius,np)
            pair.require(np.allclose(full['bounds'],previous['rows'][side][name]['seam']['bounds'],rtol=1e-12,atol=1e-8),
                         'v937 aggregate seam bound reproduced')
            bands = {}
            for band, frames in BANDS.items():
                select = np.isin(endpoints,frames)
                bands[band] = compare(r[select],c[select],radius,np)
            combined = sum(len(BANDS[band])*row['center'] for band,row in bands.items())/len(endpoints)
            pair.require(np.isclose(combined,full['center'],rtol=1e-12,atol=1e-8), 'Prediction band energy closure')
            rows[side][name] = dict(full=full,bands=bands,shared_target_seam_rms_m_s3=interval)
    anchored = {side:rows[side][name]['bands'] for side,name in (('left',OWN),('right',BASE))}
    return dict(rows=rows, anchored=anchored, first_30_exact=True, face_exact=True,
                hypothesis_supported=any(row['later']['sign']=='lower' for row in anchored.values()),
                scope='Marginal bounds allowing the entire shared seam target norm on either band. Simultaneous bounds are constrained by the same target.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v939 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_world_wrist_seam_localization.py'),
        contract=state['contract'], case='04000/1234', bands=BANDS,
        hypothesis='At least one of the two certified v937 seam gains persists at the later two seams for all targets admitted by the full seam norm.',
        controls='Three bound open predictions, same draws, nine original seam D3 endpoints and v936 shared target norm.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        v938 = med.bound_json(state['source_state'])
        v937 = med.bound_json(v938['source_state'])
        v936 = med.bound_json(v937['source_state'])
        target = med.bound_json(v936['result'])
        previous_bounds = med.bound_json(v937['result'])
        previous = state
        for _ in range(24):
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
        result = analyze(trajectories, stats, skeleton, target, previous_bounds, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WORLD_WRIST_SEAM_LOCALIZATION', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
