"""Split the published cross-block wrist amplitude change into centroid and spread terms."""
import os
import time

from assets import c010_e9_full_history_warm_wrist_amplitude as prior

pair, med, joint = prior.pair, prior.med, prior.joint
admission, oracle = prior.admission, prior.oracle
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '59392eb76494c912078cc016aaffbe4b701ea29ca81b4b6d1dd0cb5bcb902189'
OUT = ROOT / 'logs/c010_fm_e9_full_history_right_wrist_centroid_LOCAL_20261113_v2'
FIRST_STOP = ROOT / 'logs/c010_fm_e9_full_history_right_wrist_centroid_LOCAL_20261113_v1/STOP.json'
PREFLIGHT_STOP = ROOT / 'logs/c010_fm_e9_full_history_right_wrist_centroid_preflight_LOCAL_20261113_v1/STOP.json'
UNIT = 'C010_FM_E9_FULL_HISTORY_RIGHT_WRIST_CROSS_BLOCK_CENTROID'
LIMIT = 45
BLOCKS = ((0, 30), (30, 40), (40, 50), (50, 60))


def analyze(reference, own, skeleton, stats, anchor, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(name)] for name in ('LHand', 'RHand')]
    positions = []
    for motion in (reference, own):
        angles = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60, 47, 3)
        positions.append(deps['fk'](angles, skeleton)[2][:, nodes]*100)
    pair.require(np.array_equal(positions[0][:30], positions[1][:30]), 'Identical first block positions')

    def moments(points):
        means, variances = [], []
        for start, stop in BLOCKS:
            segment = points[start:stop]
            mean = segment.mean(axis=0)
            means.append(mean)
            variances.append(np.square(segment-mean).sum(-1).mean(0))
        return np.array(means), np.array(variances)

    (m0, v0), (m1, v1) = map(moments, positions)
    sizes = [stop-start for start, stop in BLOCKS]
    changed_spread = v1-v0
    rows = {}
    for i, ni in enumerate(sizes):
        for j in range(i, len(sizes)):
            nj = sizes[j]
            centroid = ni*nj*(np.square(m1[i]-m1[j]).sum(-1)-np.square(m0[i]-m0[j]).sum(-1))
            first_spread = ni*nj*changed_spread[i]
            second_spread = ni*nj*changed_spread[j] if i != j else np.zeros_like(first_spread)
            total = centroid+first_spread+second_spread
            expected = anchor['full_pair_group_squared_change_cm2'][f'{i}{j}']
            pair.require(np.allclose(total, expected, rtol=0, atol=1e-8), 'All pair group sums match v925')
            rows[f'{i}{j}'] = dict(centroid=centroid.tolist(), first_spread=first_spread.tolist(),
                                   second_spread=second_spread.tolist(), total=total.tolist())
    components = ('centroid', 'first_spread', 'second_spread', 'total')
    aggregate = {key: np.asarray([row[key] for row in rows.values()]).sum(0).tolist() for key in components}
    cold_to_warm = {key: np.asarray([rows[name][key] for name in ('01', '02', '03')]).sum(0).tolist()
                    for key in components}
    checks = dict(right_full_centroid_majority=aggregate['centroid'][1] < .5*aggregate['total'][1] < 0,
                  right_next_centroid_counters_spread=rows['02']['centroid'][1] < 0 < rows['02']['second_spread'][1])
    return dict(pair_groups=rows, full=aggregate, cold_to_warm=cold_to_warm, checks=checks,
                full_amplitude_anchor=anchor['spans']['0:60'], next_amplitude_anchor=anchor['spans']['40:50'],
                face_exact=anchor['face_exact'])


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v925')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    v924 = med.bound_json(state['source_state'])
    scored_state = med.bound_json(med.bound_json(v924['claim'])['scores'])
    v915 = v924
    for _ in range(9):
        v915 = med.bound_json(v915['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        preflight_stop=admission.digest(PREFLIGHT_STOP), first_stop=admission.digest(FIRST_STOP),
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_right_wrist_centroid_recover.py'),
        hypothesis='In both recordings the centroid term accounts for over half of the right full-span squared-amplitude decrease, and next-window centroid change counters the increased within-window spread.',
        controls='Full own history versus bound v839 baseline-history reconstruction with fixed first 30 frames and suffix draws.',
        cases=['03000', '04000'], windows=[[30,40],[40,50],[50,60],[0,60]], cpu_threads=1, limit_seconds=LIMIT,
        full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, all-group parity or time failure; retain claim and STOP.'))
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
        audit = med.bound_json(states[845]['partial_target_free'])
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        rows = {}
        for name, case, base_root, base_binding, own_root, own_binding, source in (
            ('03000', oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'], med.current_run.OUT,
             states[838]['generation'], oracle.transfer.SOURCE),
            ('04000', pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'], med.current_run.factorial.OUT,
             states[837]['generation'], info['proposed_contract']['source_binding']),
        ):
            base, own, _ = oracle.load_pair(info, case, base_root, base_binding, own_root, own_binding, np)
            reference = np.concatenate((own[:30], base[30:]))
            saved = np.load(pair.read_bound(scored_state['diagnostic_capture_bindings'][name]), allow_pickle=False)
            pair.require(np.array_equal(reference, saved) and np.array_equal(reference[:30], own[:30]), 'Exact v839 diagnostic')
            skeleton = metric._source(med.bound_json(source), deps['names'], np)
            rows[name] = analyze(reference, own, skeleton, stats, anchor['rows'][name], deps)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_RIGHT_WRIST_CROSS_BLOCK_CENTROID', rows=rows,
            hypothesis_supported=all(all(row['checks'].values()) for row in rows.values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
