"""Bound the right-history seam D3 cost from two distances to a common target."""
import os
import time

from assets import c010_e9_history_partition_published_support as prior
from assets import c010_e9_existing_history_next_wrist_scale as inputs

pair, med, joint, warm = inputs.pair, inputs.med, inputs.joint, inputs.warm
admission = inputs.admission
ROOT, CURRENT = inputs.ROOT, inputs.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'afef0619a4d068925d5cbb0f1756137b6c9840908258266b018a6c4f668e5136'
OUT = ROOT / 'logs/c010_fm_e9_right_history_seam_target_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_SEAM_TARGET_BOUND'
LIMIT = 45


def analyze(trajectories, stats, anchor, metric, deps):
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
    for side, key in (('left_arm', prior.prior.LEFT_SEAM), ('right_arm', prior.prior.RIGHT_SEAM)):
        ids = list(groups[side])
        scale = np.sqrt(len(ids)*len(endpoints))
        b, o, r = ((vectors[name][:,ids]/scale).ravel() for name in ('baseline_history','own_history','right_history'))
        a = anchor['fields'][key]['baseline_history']
        c = anchor['fields'][key]['own_history']
        axis = o-b
        displacement = r-b
        separation = float(axis@axis)
        pair.require(separation > 0, 'Distinct reference predictions')
        projected = (a+separation-c)/(2*separation)*axis
        radius_sq = a-float(projected@projected)
        transverse = displacement-float(displacement@axis)/separation*axis
        transverse_norm = float(np.linalg.norm(transverse))
        pair.require(radius_sq > 0 and transverse_norm > 0, 'Nondegenerate shared-target sphere')
        center = a+float(displacement@displacement)-2*float(projected@displacement)
        radius = np.sqrt(radius_sq)
        half = 2*radius*transverse_norm
        witnesses = []
        for sign in (1,-1):
            residual = projected+sign*radius*transverse/transverse_norm
            pair.require(np.allclose([residual@residual,(residual-axis)@(residual-axis)], [a,c], rtol=1e-12, atol=1e-8),
                         'Both reference costs verified for witness')
            witnesses.append(float((residual-displacement)@(residual-displacement)))
        bounds = [float(center-half),float(center+half)]
        pair.require(np.allclose(bounds,witnesses,rtol=1e-12,atol=1e-8), 'Analytical extrema attain bounds')
        differences = {name:[x-value for x in bounds] for name,value in (('baseline_history',a),('own_history',c))}
        rows[side] = dict(known_costs=dict(baseline_history=a,own_history=c), right_history_cost_bounds=bounds,
                          difference_bounds=differences, preferred_cost=min(a,c),
                          preferred_comparison_identified=not bounds[0] <= min(a,c) <= bounds[1])
    return dict(rows=rows, endpoints=endpoints, hypothesis_supported=any(row['preferred_comparison_identified'] for row in rows.values()),
                scope='Exact per-arm Euclidean D3-vector bounds given two known squared distances. SO(3) trajectory and other costs not imposed.')


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v932')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    previous = state
    for _ in range(17):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_seam_target_bound.py'),
        hypothesis='Two shared-target distances identify the right-history cost direction against the preferred endpoint on at least one arm.',
        controls='Three bound open predictions, nine original seam endpoints and two published costs for the same target per arm.',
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
        result = analyze(trajectories, stats, anchor, metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_SEAM_TARGET_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
