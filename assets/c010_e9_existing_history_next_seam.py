"""Attribute observed frame-40 D3 changes to the two sides of its stencil."""
import math
import os
import time

from assets import c010_e9_existing_history_next_commit as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '261b458a85534b90f2216a72c816d6494d381b5fb0202e28d15bcbe92780cb1e'
OUT = ROOT / 'logs/c010_fm_e9_existing_history_next_seam_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_EXISTING_HISTORY_NEXT_SEAM_ENDPOINT_FACTORIAL'
LIMIT = 45


def analyze(trajectories, stats, original, metric, deps):
    np, torch = deps['np'], deps['torch']
    groups, _ = deps['groups'](deps['names'])
    norm = dict(mean_axis_angle=stats[0], std_axis_angle=stats[1], face_mean=np.zeros(51), face_std=np.ones(51))

    def vectors(before, after):
        frames = np.concatenate((before[37:40], after[40:43]))
        rotation, face = deps['physical'](torch.from_numpy(frames[None].astype(np.float64)), **norm)
        return deps['temporal'](rotation, face, metric.DT)[0][2][0]

    rows = {}
    for label, names in (('right_given_baseline', ('baseline_history', 'right_history')),
                         ('other_given_right', ('right_history', 'own_history'))):
        a, b = (trajectories[name] for name in names)
        cells = {ij: vectors(pre, post) for ij, pre, post in (('00', a, a), ('10', b, a), ('01', a, b), ('11', b, b))}
        sides = {}
        for side in ('left', 'right'):
            ids = list(groups[side+'_arm'])
            d = {key: value[:, ids] for key, value in cells.items()}
            energy = {key: value.square().sum(-1).mean(-1) for key, value in d.items()}
            pre = energy['10'] - energy['00']
            post = energy['01'] - energy['00']
            total = energy['11'] - energy['00']
            interaction = energy['11'] - energy['10'] - energy['01'] + energy['00']
            pair.require(torch.allclose(pre+post+interaction, total, rtol=0, atol=1e-8), 'Scalar factorial closure')
            source = original['windows']['40']['contrasts'][label]['arms'][side]
            expected = torch.tensor(source['delta_d3'][:3], dtype=torch.float64)
            pair.require(torch.allclose(d['11']-d['00'], expected, rtol=0, atol=1e-9) and
                         math.isclose(float(total.mean()), source['seam']['delta_energy'], abs_tol=1e-8), 'v916 vector and scalar parity')
            # The vector-level mixed term can be nonzero for relative SO(3) logs.
            vector_interaction = d['11'] - d['10'] - d['01'] + d['00']
            effects = dict(pre_only=pre, post_only=post, interaction=interaction, total=total,
                           pre_average=pre+interaction/2, post_average=post+interaction/2)
            sides[side] = dict(cell_energy={key: value.tolist() for key, value in energy.items()},
                energy_by_endpoint={key: value.tolist() for key, value in effects.items()},
                energy_mean={key: float(value.mean()) for key, value in effects.items()},
                vector_interaction_norm=float(vector_interaction.norm()),
                delta_d3={key: (value-d['00']).tolist() for key, value in d.items() if key != '00'})
        rows[label] = sides
    checks = {}
    for label, sides in rows.items():
        left = sides['left']['energy_mean']
        checks[label] = dict(post_only_negative=left['post_only'] < 0,
                            post_dominates_symmetric_contributions=abs(left['post_average']) > abs(left['pre_average']))
    return dict(rows=rows, checks=checks, endpoints=[40, 41, 42],
                hypothesis_supported=all(all(values.values()) for values in checks.values()))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v916')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    original = med.bound_json(state['result'])
    previous = med.bound_json(state['source_state'])
    evidence = med.bound_json(previous['claim'])['evidence']
    plan = med.bound_json(med.bound_json(state['contract'])['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=prior.admission.digest(SOURCE), contract=state['contract'],
        implementation=prior.admission.digest(ROOT/'assets/c010_e9_existing_history_next_seam.py'),
        hypothesis='For both left-arm history contrasts, post-seam swap alone lowers frame-40 seam D3 energy, and its absolute symmetric contribution is larger than the pre-seam contribution.',
        controls='Three open bound E9 captures; cross frames 37:40 and 40:43 with fixed no-edit control and original pure trajectories.',
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, parity, factorial closure or time failure; preserve claim and STOP.'))
    try:
        for key in (*prior.admission.INHERITED, 'feedback_attention_first_stop'):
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
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        trajectories = dict(zip(prior.tradeoff.CELLS, (baseline, right, own)))
        audit = med.bound_json(evidence['history']['evidence'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[:40]) == plan['design']['common_saved_sha256'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        result = analyze(trajectories, stats, original, metric, deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_EXISTING_HISTORY_NEXT_SEAM_ENDPOINT_FACTORIAL', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
