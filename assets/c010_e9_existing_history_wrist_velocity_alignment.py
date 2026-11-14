"""Separate step lengths and directions in the equal-amplitude wrist D3 accounting."""
import os
import time

from assets import c010_e9_existing_history_wrist_pair_lag as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'deb404f55752e6419c29a29c4601cb523485de019904082de9701dfee26c6cc6'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_wrist_velocity_alignment_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_WRIST_VELOCITY_ALIGNMENT'
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchor, scale_anchor, dt, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand', 'RHand')]
    wrists = {}
    for name, motion in trajectories.items():
        aa = (motion[40:50, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
        wrists[name] = deps['fk'](aa, skeleton)[2][:, nodes]

    def step_terms(x):
        v = np.diff(x, axis=0)
        lengths = np.linalg.norm(v, axis=-1)
        product = lengths[:-1]*lengths[1:]
        pair.require((product > 0).all(), 'Nonzero adjacent step lengths')
        cosine = (v[:-1]*v[1:]).sum(-1)/product
        return lengths[:-1]**2+lengths[1:]**2, product, cosine

    rows = {}
    for label, a, b in (('right_given_baseline', 'baseline_history', 'right_history'),
                        ('other_given_right', 'right_history', 'own_history')):
        sides = {}
        for index, side in enumerate(('left', 'right')):
            before, after = wrists[a][:, index], wrists[b][:, index]
            ref = scale_anchor['rows'][label][side]
            matched = after.mean(0)+(after-after.mean(0))/ref['scale']
            sq0, prod0, cos0 = step_terms(before)
            sq1, prod1, cos1 = step_terms(matched)
            pair_change = np.square(matched[2:]-matched[:-2]).sum(-1)-np.square(before[2:]-before[:-2]).sum(-1)
            # Symmetric split of the product change 2*(p1*c1 - p0*c0).
            terms = dict(step_squares=sq1-sq0, length_product=(prod1-prod0)*(cos0+cos1),
                         direction_cosine=(cos1-cos0)*(prod0+prod1))
            pair.require(np.allclose(sum(terms.values()), pair_change, rtol=0, atol=1e-14), 'Two-step distance closure')
            weighted = {key: -3*(value[:-1]+value[1:])/dt**6 for key, value in terms.items()}
            old = anchor['rows'][label][side]['d3_contribution_by_lag'][1]
            total = sum(weighted.values())
            pair.require(np.allclose(total, old, rtol=0, atol=1e-8), 'Original seven endpoint weights')
            means = {key: float(x.mean()) for key, x in weighted.items()}
            means['length_total'] = means['step_squares']+means['length_product']
            means['total'] = float(total.mean())
            cosine = means['direction_cosine']
            sides[side] = dict(means=means, by_endpoint={key: x.tolist() for key, x in weighted.items()},
                               total_by_endpoint=total.tolist(), raw_cosine_before=cos0.tolist(), raw_cosine_after=cos1.tolist(),
                               direction_dominates=cosine*means['total'] > 0 and abs(cosine) > abs(means['length_total']))
        rows[label] = sides
    return dict(rows=rows, endpoints=anchor['endpoints'], units='m^2/s^6',
                hypothesis_supported=all(row['left']['direction_dominates'] for row in rows.values()))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v921')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    scale_state = med.bound_json(state['source_state'])
    scale_anchor = med.bound_json(scale_state['result'])
    previous = scale_state
    for _ in range(5):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_wrist_velocity_alignment.py'),
        hypothesis='In both left-wrist contrasts, the direction-cosine term has the sign of the net two-frame D3 contribution and exceeds the combined step-length terms.',
        controls='Three bound open captures with v920 equal-amplitude scale, v921 lag-two stencil, and symmetric split of direction and length.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, zero step, decomposition or time failure; preserve claim and STOP.'))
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
        result = analyze(trajectories, stats, skeleton, anchor, scale_anchor, metric.DT, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_WRIST_VELOCITY_ALIGNMENT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
