"""Compare local angular and world-position jerk for the existing E9 histories."""
import os
import time

from assets import c010_e9_existing_history_next_seam as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission = prior.prior.admission
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '29cf9b93319c249ae039c85c0037aa4b37e0711a329d2bd0559c9c0f1a432a25'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_next_interior_world_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_NEXT_INTERIOR_WORLD_D3'
LIMIT = 45
NAMES = ('LArm1', 'LHand', 'RArm1', 'RHand')


def analyze(trajectories, stats, skeleton, original, metric, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in NAMES]
    xyz = {}
    for name, motion in trajectories.items():
        aa = (motion[40:50, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(10, 47, 3)
        xyz[name] = deps['fk'](aa, skeleton)[2][:, nodes]
    i, j = np.triu_indices(10, 1)
    amplitudes = {key: (100*np.sqrt(np.square(p[i]-p[j]).sum(-1).mean(0))).tolist()
                  for key, p in xyz.items()}
    for key, values in amplitudes.items():
        anchor = original['windows']['40']['cells'][key]['wrist_rms_cm']
        pair.require(np.allclose([values[1], values[3]], [anchor['left'], anchor['right']], atol=2e-9, rtol=0),
                     'v916 bilateral wrist amplitude anchor')

    jerk = {key: np.diff(p, n=3, axis=0)/metric.DT**3 for key, p in xyz.items()}
    rows = {}
    for label, a, b in (('right_given_baseline', 'baseline_history', 'right_history'),
                        ('other_given_right', 'right_history', 'own_history')):
        baseline, after = jerk[a], jerk[b]
        change = after-baseline
        squared = np.square(change).sum(-1)
        cross = 2*(baseline*change).sum(-1)
        net = np.square(after).sum(-1)-np.square(baseline).sum(-1)
        pair.require(np.allclose(squared+cross, net, atol=1e-10, rtol=1e-9), 'World D3 energy closure')
        local = original['windows']['40']['contrasts'][label]['arms']
        pair.require(local['left']['interior']['delta_energy'] > 0, 'Original angular D3 increase')
        rows[label] = {name: dict(delta_vector=change[:, n].tolist(), delta_energy_by_endpoint=net[:, n].tolist(),
                                 baseline_energy=float(np.square(baseline[:, n]).sum(-1).mean()),
                                 changed_energy=float(np.square(after[:, n]).sum(-1).mean()),
                                 vector_energy=float(squared[:, n].mean()), baseline_cross=float(cross[:, n].mean()),
                                 net_energy=float(net[:, n].mean()), increasing_endpoints=int((net[:, n] > 0).sum()),
                                 peak_positive_delta=max(0., float(net[:, n].max())),
                                 amplitude_before_cm=amplitudes[a][n], amplitude_after_cm=amplitudes[b][n])
                       for n, name in enumerate(NAMES)}
    checks = {label: {name: row[name]['net_energy'] > 0 for name in NAMES[:2]} for label, row in rows.items()}
    return dict(rows=rows, endpoints=list(range(43, 50)), local_to_world_checks=checks,
                hypothesis_supported=all(all(row.values()) for row in checks.values()),
                source_coordinate_convention=skeleton['root_policy'], unit='m^2/s^6')


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v917')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    previous = med.bound_json(state['source_state'])
    original = med.bound_json(previous['result'])
    evidence = med.bound_json(med.bound_json(med.bound_json(previous['source_state'])['claim'])['evidence']['history']['state'])
    tradeoff_state = med.bound_json(med.bound_json(previous['claim'])['history']['state'])
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        implementation=admission.digest(ROOT/'assets/c010_e9_existing_history_next_interior_world.py'),
        hypothesis='Both left elbow and wrist world-coordinate D3 mean self-energies increase in both historical contrasts on endpoints 43..49.',
        controls='Three open E9 captures, unchanged D3 stencil convention and bound fixed-root skeleton. Wrist amplitude anchor is v916.',
        costs=['bilateral elbow and wrist D3 vectors, vector energy, cross term, positive endpoints and amplitude'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, geometry, closure or time failure; preserve claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop'):
            pair.read_bound(state[key])
        states = {875: tradeoff_state}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        trajectories = dict(zip(prior.prior.tradeoff.CELLS, (baseline, right, own)))
        audit = med.bound_json(evidence['partial_target_free'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[:40]) == plan['design']['common_saved_sha256'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, original, metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_NEXT_INTERIOR_WORLD_D3', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
