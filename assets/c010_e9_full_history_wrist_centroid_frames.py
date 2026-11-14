"""Attribute cold-to-warm wrist centroid changes to observed frame support."""
import os
import time

from assets import c010_e9_full_history_right_wrist_centroid_recover as prior

pair, med, joint = prior.pair, prior.med, prior.joint
admission, oracle = prior.admission, prior.oracle
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '6034a7579bc1e4d2e80afefd0bb2e22ed64cce0d323a3a4122f9b49d5540c768'
OUT = ROOT / 'logs/c010_fm_e9_full_history_wrist_centroid_frames_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_WRIST_CENTROID_FRAME_SUPPORT'
LIMIT = 45


def analyze(reference, own, skeleton, stats, anchor, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    positions = []
    for motion in (reference, own):
        angles = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60, 47, 3)
        positions.append(deps['fk'](angles, skeleton)[2][:, nodes]*100)
    p0, p1 = positions
    pair.require(np.array_equal(p0[:30], p1[:30]), 'Identical first 30 wrist frames')
    cold = p0[:30].mean(axis=0)
    pair_count = 300
    rows = {}
    for j, (start, stop) in enumerate(prior.BLOCKS[1:], 1):
        a, b = p0[start:stop], p1[start:stop]
        radial = a.mean(axis=0)-cold
        delta = (b-a)/len(a)
        displacement = delta.sum(axis=0)
        linear = pair_count*(2*radial*delta).sum(-1)
        quadratic = pair_count*(displacement*delta).sum(-1)
        allocated = linear+quadratic
        full = pair_count*(np.square(radial+displacement).sum(-1)-np.square(radial).sum(-1))
        expected = anchor['pair_groups'][f'0{j}']['centroid']
        pair.require(np.allclose(allocated.sum(0), full, atol=1e-8, rtol=0) and
                     np.allclose(full, expected, atol=1e-8, rtol=0), 'Original centroid term and frame allocation close')
        first, last = delta[:3].sum(0), delta[3:].sum(0)
        def only(shift):
            return pair_count*(2*radial*shift+shift**2).sum(-1)
        head_only, tail_only = only(first), only(last)
        interaction = pair_count*(2*first*last).sum(-1)
        pair.require(np.allclose(head_only+tail_only+interaction, full, atol=1e-8, rtol=0) and
                     np.allclose(head_only+.5*interaction, allocated[:3].sum(0), atol=1e-8, rtol=0),
                     'Exact first-three by last-seven contrast')
        rows[f'{start}:{stop}'] = dict(frames=list(range(start, stop)),
            linear_by_frame=linear.tolist(), quadratic_by_frame=quadratic.tolist(),
            exact_by_frame=allocated.tolist(), first_three=allocated[:3].sum(0).tolist(),
            last_seven=allocated[3:].sum(0).tolist(), total=full.tolist(),
            first_three_only=head_only.tolist(), last_seven_only=tail_only.tolist(), interaction=interaction.tolist(),
            right_first_three_explains_majority=bool(full[1] < 0 and head_only[1] < .5*full[1] and
                                                     allocated[:3, 1].sum() < .5*full[1]))
    totals = {key: np.asarray([row[key] for row in rows.values()]).sum(0).tolist()
              for key in ('first_three', 'last_seven', 'total', 'first_three_only', 'last_seven_only', 'interaction')}
    pair.require(np.allclose(totals['total'], anchor['cold_to_warm']['centroid'], atol=1e-8, rtol=0),
                 'All cold-to-warm centroid terms close')
    return dict(rows=rows, cold_to_warm=totals, wrist_order=['left', 'right'], units='cm^2',
                face_exact=bool(np.array_equal(reference[:, 141:], own[:, 141:])))


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v926')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    v925 = med.bound_json(state['source_state'])
    v924 = med.bound_json(v925['source_state'])
    scored_state = med.bound_json(med.bound_json(v924['claim'])['scores'])
    v915 = v924
    for _ in range(9):
        v915 = med.bound_json(v915['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        inherited_stops=[state['centroid_preflight_stop'], state['centroid_serialization_stop']],
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_wrist_centroid_frames.py'),
        hypothesis='In both recordings and all three warm windows, the first three frames alone and their symmetric allocation each explain more than half of the right-wrist centroid decrease relative to the cold block.',
        controls='Full own history versus bound v839 baseline-history reconstruction with fixed first 30 frames and suffix draws.',
        cases=['03000', '04000'], windows=[[30,40],[40,50],[50,60],[0,60]], cpu_threads=1, limit_seconds=LIMIT,
        full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, all-group parity or time failure; retain claim and STOP.'))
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_WRIST_CENTROID_FRAME_SUPPORT', rows=rows,
            hypothesis_supported=all(block['right_first_three_explains_majority'] for row in rows.values() for block in row['rows'].values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
