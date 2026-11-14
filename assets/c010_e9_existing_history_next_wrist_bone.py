"""Decompose the observed wrist D3 change into elbow and relative-bone terms."""
import os
import time

from assets import c010_e9_existing_history_next_interior_world as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a802aaccb91722b9d40f993c41f6a1417d3489fb168feafa64a6e750ae054161'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_next_wrist_bone_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_NEXT_WRIST_BONE_VECTOR_D3'
LIMIT = 45


def analyze(trajectories, stats, skeleton, original, dt, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in prior.NAMES]
    positions = {}
    for name, motion in trajectories.items():
        aa = (motion[40:50, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
        positions[name] = deps['fk'](aa, skeleton)[2][:, nodes]
    rows = {}
    for label, a, b in (('right_given_baseline', 'baseline_history', 'right_history'),
                        ('other_given_right', 'right_history', 'own_history')):
        sides = {}
        for side, offset in (('left', 0), ('right', 2)):
            def components(points):
                elbow = points[:, offset]
                wrist = points[:, offset+1]
                return tuple(np.diff(x, n=3, axis=0)/dt**3 for x in (elbow, wrist-elbow, wrist))

            e0, b0, w0 = components(positions[a])
            e1, b1, w1 = components(positions[b])
            de, db, dw = e1-e0, b1-b0, w1-w0
            dot = lambda x, y: (x*y).sum(-1)
            elbow_cross, bone_cross = 2*dot(w0, de), 2*dot(w0, db)
            elbow_self = dot(e1, e1)-dot(e0, e0)
            bone_self = dot(b1, b1)-dot(b0, b0)
            elbow_bone = 2*(dot(e1, b1)-dot(e0, b0))
            net = dot(w1, w1)-dot(w0, w0)
            base_cross = 2*dot(w0, dw)
            old = original['rows'][label][prior.NAMES[offset+1]]
            pair.require(np.allclose(de+db, dw, rtol=0, atol=1e-10) and
                         np.allclose(elbow_cross+bone_cross, base_cross, rtol=0, atol=1e-8) and
                         np.allclose(elbow_self+bone_self+elbow_bone, net, rtol=0, atol=1e-8) and
                         np.allclose(net, old['delta_energy_by_endpoint'], rtol=0, atol=1e-8) and
                         np.allclose(dw, old['delta_vector'], rtol=0, atol=1e-10), 'World D3 component and v918 closure')
            terms = dict(elbow_cross_with_original_wrist=elbow_cross, bone_cross_with_original_wrist=bone_cross,
                         original_wrist_cross=base_cross, elbow_self=elbow_self, bone_self=bone_self,
                         elbow_bone_cross_change=elbow_bone, elbow_delta_squared=dot(de, de),
                         bone_delta_squared=dot(db, db), delta_elbow_bone_cross=2*dot(de, db), wrist_net=net)
            means = {key: float(value.mean()) for key, value in terms.items()}
            sides[side] = dict(terms_by_endpoint={key: value.tolist() for key, value in terms.items()}, means=means,
                               delta_elbow=de.tolist(), delta_relative_bone=db.tolist(), delta_wrist=dw.tolist(),
                               bone_dominates_negative_cross=means['bone_cross_with_original_wrist'] < 0 and
                               abs(means['bone_cross_with_original_wrist']) > abs(means['elbow_cross_with_original_wrist']))
        rows[label] = sides
    return dict(rows=rows, endpoints=original['endpoints'], units='m^2/s^6',
                hypothesis_supported=all(row['left']['bone_dominates_negative_cross'] for row in rows.values()))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v918')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    original = med.bound_json(state['result'])
    v917 = med.bound_json(state['source_state'])
    v916 = med.bound_json(v917['source_state'])
    v915 = med.bound_json(v916['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_next_wrist_bone.py'),
        hypothesis='In both left-wrist contrasts the bone-vector term is negative and exceeds the elbow translation term in absolute mean cross energy.',
        controls='Same three open captures, fixed skeleton and only endpoints 43..49. Exact decomposition and v918 vector and scalar parity.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, closure or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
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
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, original, metric.DT, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_NEXT_WRIST_BONE_VECTOR_D3', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
