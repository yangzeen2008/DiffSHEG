"""Test a uniform wrist-amplitude scaling null on three open E9 captures."""
import os
import time

from assets import c010_e9_existing_history_next_wrist_bone as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '555740e35fe54d6ef748d8571afdf0f795f0b880df973ba8ebc400350fc9d0c2'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_next_wrist_scale_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_NEXT_WRIST_SCALE_NULL'
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchor, dt, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand', 'RHand')]
    wrists = {}
    for key, motion in trajectories.items():
        aa = (motion[40:50, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
        wrists[key] = deps['fk'](aa, skeleton)[2][:, nodes]

    i, j = np.triu_indices(10, 1)

    def amplitude(points):
        return float(np.sqrt(np.square(points[i]-points[j]).sum(-1).mean())*100)

    def energy(points):
        return np.square(np.diff(points, n=3, axis=0)/dt**3).sum(-1)

    rows = {}
    for label, a, b in (('right_given_baseline', 'baseline_history', 'right_history'),
                        ('other_given_right', 'right_history', 'own_history')):
        sides = {}
        for index, (side, name) in enumerate((('left', 'LHand'), ('right', 'RHand'))):
            before, after = wrists[a][:, index], wrists[b][:, index]
            amp_before, amp_after = amplitude(before), amplitude(after)
            pair.require(amp_before > 0 and amp_after > 0, 'Finite nonzero amplitudes')
            ratio = amp_after/amp_before
            scale_only = before.mean(0) + ratio*(before-before.mean(0))
            equal_amplitude = after.mean(0) + (after-after.mean(0))/ratio
            e0, e1 = energy(before), energy(after)
            observed = e1-e0
            scaled = energy(scale_only)
            matched = energy(equal_amplitude)
            scale_term = (ratio**2-1)*e0
            shape_term = observed-scale_term
            restored = matched-e0
            pair.require(np.allclose(scaled, e0+scale_term, atol=1e-9, rtol=1e-10) and
                         np.allclose(shape_term, ratio**2*restored, atol=1e-9, rtol=1e-10) and
                         np.isclose(amplitude(scale_only), amp_after, atol=2e-9, rtol=0) and
                         np.isclose(amplitude(equal_amplitude), amp_before, atol=2e-9, rtol=0),
                         'Scale, amplitude and residual identity')
            old = anchor['rows'][label][name]
            pair.require(np.allclose([amp_before, amp_after], [old['amplitude_before_cm'], old['amplitude_after_cm']], atol=2e-9, rtol=0)
                         and np.allclose(observed, old['delta_energy_by_endpoint'], atol=1e-8, rtol=0),
                         'v918 amplitude and energy parity')
            means = dict(observed=float(observed.mean()), scale_only=float(scale_term.mean()),
                         shape_residual=float(shape_term.mean()), equal_amplitude=float(restored.mean()))
            fraction = means['scale_only']/means['observed'] if means['observed'] else None
            sides[side] = dict(amplitude_before_cm=amp_before, amplitude_after_cm=amp_after, scale=ratio,
                means=means, scale_fraction_of_observed=fraction,
                endpoint_deltas=dict(observed=observed.tolist(), scale_only=scale_term.tolist(),
                                     shape_residual=shape_term.tolist(), equal_amplitude=restored.tolist()),
                equal_amplitude_increasing_endpoints=int((restored > 0).sum()),
                equal_amplitude_peak_increase=max(0., float(restored.max())))
        rows[label] = sides
    checks = {key: dict(scale_explains_less_than_half=0 <= row['left']['scale_fraction_of_observed'] < .5,
                        equal_amplitude_keeps_reduction=row['left']['means']['equal_amplitude'] < 0)
              for key, row in rows.items()}
    return dict(rows=rows, checks=checks, endpoints=anchor['endpoints'], unit='m^2/s^6',
                hypothesis_supported=all(all(check.values()) for check in checks.values()))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v919')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    v918 = med.bound_json(state['source_state'])
    anchor = med.bound_json(v918['result'])
    previous = v918
    for _ in range(3):
        previous = med.bound_json(previous['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_next_wrist_scale.py'),
        hypothesis='Uniform scaling explains less than half of the left-wrist D3 reduction in both contrasts, and both reductions persist after matching amplitude.',
        controls='The same three open captures and ten-frame RMS amplitude. Scale baseline and edited wrist trajectories around their own centroids; mathematical diagnostic only.',
        costs=['bilateral scale-only and equal-amplitude D3, residuals by endpoint, amplitude and parity'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, scale identity, anchor or time failure; preserve claim and STOP.'))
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_NEXT_WRIST_SCALE_NULL', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
