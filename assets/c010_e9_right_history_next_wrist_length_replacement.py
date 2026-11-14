"""Check the amplitude and D3 costs of swapping right wrist step lengths."""

import os
import time

from assets import c010_e9_right_history_next_wrist_velocity_geometry as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as seam
from assets import c010_e9_right_history_wrist_amplitude as amplitude


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
LIMIT, SPAN, EPS = prior.LIMIT, prior.SPAN, prior.EPS
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '94af48065a8a1ae757c89252920d9eff2a4606706ee63eda93531843a35ba328'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_length_replacement_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_LENGTH_REPLACEMENT'


def analyze(trajectories, stats, skeleton, anchors, metric, deps):
    np = deps['np']
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30],own[:30]) and np.array_equal(m[:,141:],own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face in original captures')
    start, stop = SPAN
    node = skeleton['joint_nodes'][deps['names'].index('RHand')]
    positions = {}
    for name, motion in trajectories.items():
        aa = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[name] = deps['fk'](aa,skeleton)[2][:,node]*100
    vectors = np.diff(positions[RIGHT][start:stop],axis=0)
    lengths = {name:np.linalg.norm(np.diff(p[start:stop],axis=0),axis=1) for name,p in positions.items()}
    pair.require(all(np.allclose(val,anchors[945]['step_lengths_cm'][name],rtol=1e-12,atol=1e-9)
                     for name,val in lengths.items()) and lengths[RIGHT].min() > EPS, 'v945 step-length parity')
    directions = vectors / lengths[RIGHT][:,None]
    support = deps['support']('cold_start',3)
    endpoints = support['endpoints'].numpy()
    seam_mask = support['masks']['seam'].numpy()
    interior_mask = support['masks']['interior'].numpy()
    masks = {'entry':seam_mask & (endpoints >= start) & (endpoints < start+3),
             'exit':seam_mask & (endpoints >= stop) & (endpoints < stop+3),
             'interior':interior_mask}
    pair.require([int(mask.sum()) for mask in masks.values()] == [3,3,48], 'Original D3 endpoint supports')
    target = anchors[936]['rows']['right']
    radii = {name:target[name]['target_intervals_m_s3'][0][1]*np.sqrt(int(support['masks'][name].sum()))
             for name in ('seam','interior')}
    derivative = {name:np.diff(p/100,n=3,axis=0)/metric.DT**3 for name,p in positions.items()}
    for name, d3 in derivative.items():
        pair.require(all(abs(np.linalg.norm(d3[mask])/np.sqrt(int(mask.sum())) -
                             target[region]['prediction_rms_m_s3'][name]) <= amplitude.TOLERANCE
                         for region,mask in (('seam',seam_mask),('interior',interior_mask))),
                     'v936 reference derivative parity')

    rows = {}
    for donor in (BASE,OWN):
        modified = positions[RIGHT].copy()
        modified[start+1:stop] = modified[start] + np.cumsum(directions*lengths[donor][:,None],axis=0)
        pair.require(np.array_equal(modified[:start+1],positions[RIGHT][:start+1]) and
                     np.array_equal(modified[stop:],positions[RIGHT][stop:]) and
                     np.allclose(np.diff(modified[start:stop],axis=0),directions*lengths[donor][:,None],
                                 rtol=1e-12,atol=1e-9), 'Exact directions, replacement lengths and fixed outside positions')
        amplitude_rows = {}
        for a,b in (SPAN,(0,60)):
            span = f'{a}:{b}'
            i,j = np.triu_indices(b-a,1)
            d = np.linalg.norm(modified[a+i]-modified[a+j],axis=1)
            fields = {}
            for field, version, value in (('rms',935,float(np.sqrt(np.square(d).mean()))),('peak',942,float(d.max()))):
                anchor = anchors[version]['rows'][span]['right']
                predictions = anchor['predictions_cm'] if field == 'rms' else anchor['peaks_cm']
                intervals = [anchor['target_interval_cm']] if field == 'rms' else anchor['target_intervals_cm']
                deltas = {}
                for name, ref in predictions.items():
                    ranges = [amplitude.error_difference_bounds(value,ref,interval) for interval in intervals]
                    deltas[name] = [min(x[0] for x in ranges),max(x[1] for x in ranges)]
                fields[field] = dict(prediction_cm=value, error_difference_cm=deltas)
            amplitude_rows[span] = fields
        candidate_d3 = np.diff(modified/100,n=3,axis=0)/metric.DT**3
        d3_rows = {band:{name:seam.compare(candidate_d3[mask],ref[mask],
                             radii['interior' if band=='interior' else 'seam'],np)
                         for name,ref in derivative.items()}
                   for band,mask in masks.items()}
        shifts = np.linalg.norm(modified-positions[RIGHT],axis=1)
        rows[donor] = dict(amplitude=amplitude_rows, d3=d3_rows, frame49_shift_cm=float(shifts[stop-1]),
                           max_shift_cm=float(shifts.max()), rms_shift_60_cm=float(np.sqrt(np.square(shifts).mean())))
    success = {name:all(row['amplitude']['40:50'][field]['error_difference_cm'][RIGHT][1] < 0
                        for field in ('rms','peak')) and
               all(row['d3'][band][RIGHT]['bounds'][1] <= 0 for band in ('exit','interior'))
               for name,row in rows.items()}
    return dict(rows=rows, certified_joint_wrist_gain=success, hypothesis_supported=any(success.values()),
                scope='World right-wrist coordinate edits only. No joint solution or motion generation was evaluated.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v945 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_length_replacement.py'),
        contract=state['contract'], case='04000/1234', span=SPAN, step_direction_threshold_cm=EPS, donors=(BASE,OWN),
        hypothesis='At least one donor lowers both next-window amplitude errors and does not increase exit-seam or interior D3 vector error for any admitted target.',
        controls='Two wrist-coordinate counterfactuals retain original directions, start point and outside frames; replace nine lengths. Compare with unchanged right-only trajectory and both full histories.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        packets = {945: state}
        for version in range(944,934,-1):
            packets[version] = med.bound_json(packets[version+1]['source_state'])
        anchors = {version: med.bound_json(packets[version]['result']) for version in (935,936,941,942,945)}
        previous = state
        for _ in range(30):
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
        result = analyze(trajectories, stats, skeleton, anchors, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_LENGTH_REPLACEMENT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
