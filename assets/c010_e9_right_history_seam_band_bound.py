"""Tighten right-history seam D3 bounds with published band differences."""
import os
import time

from assets import c010_e9_right_history_seam_target_bound as prior
from assets import c010_e9_full_history_next_target_cost as published_cost
from assets import c010_e9_existing_history_next_wrist_scale as inputs

pair, med, joint, warm = inputs.pair, inputs.med, inputs.joint, inputs.warm
admission = inputs.admission
ROOT, CURRENT = inputs.ROOT, inputs.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '9dc3e29af10eb01ba06e34649faa828bf301ed30c0d5e6e72e8f24e09f7c67f8'
OUT = ROOT / 'logs/c010_fm_e9_right_history_seam_band_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_SEAM_BAND_CONSTRAINED_BOUND'
LIMIT = 45


def analyze(trajectories, stats, anchor, published, metric, deps):
    np, torch = deps['np'], deps['torch']
    support = deps['support']('cold_start', 3)
    mask = support['masks']['seam']
    endpoints = support['endpoints'][mask].tolist()
    pair.require(endpoints == [30,31,32,40,41,42,50,51,52], 'Original nine seam endpoints')
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))
    vectors = {}
    for name, motion in trajectories.items():
        rotation, face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)), **norm)
        gesture, _ = deps['temporal'](rotation, face, metric.DT)
        vectors[name] = gesture[2][0, mask].numpy()
    groups = deps['groups'](deps['names'])[0]
    rows = {}
    for side, ref in anchor['rows'].items():
        ids = list(groups[side])
        scale = np.sqrt(len(ids)*len(endpoints))
        b, o, r = ((vectors[name][:,ids]/scale).ravel() for name in ('baseline_history','own_history','right_history'))
        a, c = (ref['known_costs'][key] for key in ('baseline_history', 'own_history'))
        first = 30*published['left_and_other_gesture_d3'][side]['history_propagation']['first_cross_seam']/9
        differences = (first, c-a-first)
        axis, displacement = o-b, r-b
        cut = 3*len(ids)*3
        parts = (slice(0,cut), slice(cut,None))
        projected, transverses = [], []
        for part, delta in zip(parts, differences):
            u, v = axis[part], displacement[part]
            norm = float(u@u)
            pair.require(norm > 0, 'Distinct predictions on both bands')
            projected.append((norm-delta)/(2*norm)*u)
            transverses.append(v-float(v@u)/norm*u)
        projected, transverse = np.concatenate(projected), np.concatenate(transverses)
        radius_sq = a-float(projected@projected)
        transverse_norm = float(np.linalg.norm(transverse))
        pair.require(radius_sq > 0 and transverse_norm > 0, 'Feasible residual sphere')
        center = a+float(displacement@displacement)-2*float(projected@displacement)
        half = 2*np.sqrt(radius_sq)*transverse_norm
        bounds = [float(center-half),float(center+half)]
        witnesses = []
        for sign in (1,-1):
            residual = projected+sign*np.sqrt(radius_sq)*transverse/transverse_norm
            changed = residual-axis
            verified = [float(np.square(changed[p]).sum()-np.square(residual[p]).sum()) for p in parts]
            pair.require(np.allclose([residual@residual,changed@changed,*verified], [a,c,*differences], rtol=1e-12,atol=1e-8),
                         'Extrema reproduce published bands and full costs')
            witnesses.append(float(np.square(residual-displacement).sum()))
        pair.require(np.allclose(bounds,witnesses,rtol=1e-12,atol=1e-8), 'Witnesses attain endpoints')
        old = ref['right_history_cost_bounds']
        pair.require(old[0]-1e-8 <= bounds[0] <= bounds[1] <= old[1]+1e-8, 'Bound must not widen')
        rows[side] = dict(cost_bounds=bounds, prior_cost_bounds=old, witness_costs=witnesses,
                          first_band_difference=differences[0], later_band_difference=differences[1],
                          width_reduction=1-(bounds[1]-bounds[0])/(old[1]-old[0]),
                          difference_bounds={name:[x-value for x in bounds] for name,value in ref['known_costs'].items()},
                          preferred_comparison_identified=not bounds[0] <= min(a,c) <= bounds[1])
    return dict(rows=rows, endpoints=endpoints, hypothesis_supported=any(row['preferred_comparison_identified'] for row in rows.values()),
                scope='Exact per-arm Euclidean vector bounds with shared target, two band differences and baseline full squared distance.')


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v933')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    previous = state
    for _ in range(18):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    pair.require(pair.file_hash(published_cost.SCORES) == published_cost.SCORE_SHA, 'Frozen v839 score state')
    scores = joint.read(published_cost.SCORES)
    published = med.bound_json(scores['result'])['results']['04000']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_seam_band_bound.py'),
        scores=admission.digest(published_cost.SCORES),
        hypothesis='Band constraints determine a sign against the better endpoint for at least one arm.',
        controls='Three bound open predictions, nine original seam endpoints and published first/later seam differences for the same target per arm.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, scale identity, anchor or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop', 'centroid_serialization_stop'):
            pair.read_bound(state[key])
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
        trajectories = dict(baseline_history=np.concatenate((own[:30], base[30:]), axis=0),
                            right_history=right, own_history=own)
        audit = med.bound_json(evidence['history']['evidence'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        result = analyze(trajectories, stats, anchor, published, metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_SEAM_BAND_CONSTRAINED_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
