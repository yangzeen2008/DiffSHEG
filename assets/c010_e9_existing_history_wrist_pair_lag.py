"""Account for equal-amplitude wrist D3 using time-lagged squared distances."""
import os
import time

from assets import c010_e9_existing_history_next_wrist_scale as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'a0ebab6dad8bd195001742384b0bc22f6e79bc2c7c0df184d934d2cdcc1c81a1'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_wrist_pair_lag_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_WRIST_NORMALIZED_PAIR_LAG'
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchor, dt, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand', 'RHand')]
    points = {}
    for cell, motion in trajectories.items():
        aa = (motion[40:50, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
        points[cell] = deps['fk'](aa, skeleton)[2][:, nodes]

    def distance(x, lag):
        return np.square(x[lag:]-x[:-lag]).sum(axis=-1)

    rows = {}
    for label, a, b in (('right_given_baseline', 'baseline_history', 'right_history'),
                        ('other_given_right', 'right_history', 'own_history')):
        wrists = {}
        for index, side in enumerate(('left', 'right')):
            before, after = points[a][:, index], points[b][:, index]
            ref = anchor['rows'][label][side]
            matched = after.mean(0)+(after-after.mean(0))/ref['scale']
            deltas = [distance(matched, lag)-distance(before, lag) for lag in range(1, 10)]
            i, j = np.triu_indices(10, 1)
            amplitude = lambda x: float(np.sqrt(np.square(x[i]-x[j]).sum(-1).mean())*100)
            pair.require(np.allclose([amplitude(before), amplitude(after), amplitude(matched)],
                         [ref['amplitude_before_cm'], ref['amplitude_after_cm'], ref['amplitude_before_cm']],
                         atol=2e-9, rtol=0), 'v920 amplitude and matching parity')
            pair.require(abs(sum(x.sum() for x in deltas)) < 1e-12, 'All 45 equal-amplitude pair deltas sum to zero')
            lag1, lag2, lag3 = deltas[:3]
            contributions = ((3*lag1[:7]+9*lag1[1:8]+3*lag1[2:9])/dt**6,
                             (-3*lag2[:7]-3*lag2[1:8])/dt**6, lag3/dt**6)
            energy_delta = sum(contributions)
            pair.require(np.allclose(energy_delta, ref['endpoint_deltas']['equal_amplitude'], atol=1e-8, rtol=0),
                         'All seven endpoint D3 energy changes close with v920')
            means = [float(x.mean()) for x in contributions]
            wrists[side] = dict(
                pairs_per_lag=list(range(9, 0, -1)),
                distance_delta_mean_cm2=[float(x.mean()*1e4) for x in deltas],
                distance_delta_sum_cm2=[float(x.sum()*1e4) for x in deltas],
                d3_contribution_by_lag=[x.tolist() for x in contributions],
                d3_contribution_means=means, d3_endpoint_changes=energy_delta.tolist(),
                adjacent_unweighted_matches_d3_sign=float(lag1.mean())*float(energy_delta.mean()) > 0,
                adjacent_weighted_dominates=means[0]*float(energy_delta.mean()) > 0 and
                    abs(means[0]) > max(abs(means[1]), abs(means[2])))
        rows[label] = wrists
    supported = all(row['left']['adjacent_unweighted_matches_d3_sign'] and
                    row['left']['adjacent_weighted_dominates'] for row in rows.values())
    return dict(rows=rows, hypothesis_supported=supported, endpoints=anchor['endpoints'],
                pair_units='cm^2', d3_units='m^2/s^6')


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v920')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    previous = state
    for _ in range(5):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_wrist_pair_lag.py'),
        hypothesis='For both left wrists, adjacent pair displacement and equal-amplitude D3 have the same change sign, and weighted lag one is the largest contribution in the same direction.',
        controls='Three bound open captures, equal ten-frame pair RMS as in v920, all 45 pairs and seven D3 endpoints.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, pair closure or D3 closure failure; preserve claim and STOP.'))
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
        result = analyze(trajectories, stats, skeleton, anchor, metric.DT, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_WRIST_NORMALIZED_PAIR_LAG', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
