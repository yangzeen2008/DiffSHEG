"""Test a common warm-window wrist centroid translation across recordings."""
import os
import time

from assets import c010_e9_full_history_wrist_centroid_frames as prior

pair, med, joint = prior.pair, prior.med, prior.joint
admission, oracle = prior.admission, prior.oracle
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '547d886dac8bd2bbb612def6b0948de23b2c5269a65c80a281a9b61128c3b195'
OUT = ROOT / 'logs/c010_fm_e9_full_history_wrist_centroid_alignment_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_FULL_HISTORY_WRIST_CENTROID_ALIGNMENT'
LIMIT = 45
COSINE_MIN = 0.9
RELATIVE_LIMIT = 0.25


def analyze(reference, own, skeleton, stats, anchor, deps):
    np = deps['np']
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    xyz = []
    for motion in (reference, own):
        aa = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60,47,3)
        xyz.append(deps['fk'](aa, skeleton)[2][:, nodes]*100)
    before, after = xyz
    pair.require(np.array_equal(before[:30], after[:30]), 'Fixed cold wrist positions')
    cold = before[:30].mean(0)
    blocks = prior.prior.BLOCKS[1:]
    reference_offsets = np.stack([before[a:b].mean(0)-cold for a,b in blocks])
    shifts = np.stack([(after[a:b]-before[a:b]).mean(0) for a,b in blocks])
    n = np.linalg.norm(reference_offsets, axis=-1)
    pair.require((n > 0).all() and (np.linalg.norm(shifts, axis=-1) > 0).all(), 'Defined directions')
    radial = (reference_offsets*shifts).sum(-1)/n
    tangential = np.linalg.norm(shifts-radial[...,None]*reference_offsets/n[...,None], axis=-1)
    actual = 300*(2*(reference_offsets*shifts).sum(-1)+np.square(shifts).sum(-1))
    expected = [anchor['rows'][f'{a}:{b}']['total'] for a,b in blocks]
    pair.require(np.allclose(actual, expected, rtol=0, atol=1e-8), 'v927 centroid parity')
    return dict(shifts_cm=shifts.tolist(), reference_offsets_cm=reference_offsets.tolist(),
                radial_cm=radial.tolist(), tangential_cm=tangential.tolist(), exact_centroid_cm2=actual.tolist())


def compare(rows, np):
    results = {}
    for case, source in (('03000','04000'), ('04000','03000')):
        item = rows[case]
        observed = np.asarray(item['shifts_cm'])
        other = np.asarray(rows[source]['shifts_cm'])
        offsets = np.asarray(item['reference_offsets_cm'])
        actual = np.asarray(item['exact_centroid_cm2'])
        fit, transfer = observed.mean(0), other.mean(0)
        norms = np.linalg.norm(observed, axis=-1)
        cross_cosine = (fit*transfer).sum(-1)/(np.linalg.norm(fit, axis=-1)*np.linalg.norm(transfer, axis=-1))
        modes = {}
        for label, shift in (('fit',fit), ('transfer',transfer)):
            predicted = 300*(2*(offsets*shift).sum(-1)+np.square(shift).sum(-1))
            rel = np.linalg.norm(observed-shift, axis=-1)/norms
            energy_rel = np.abs(predicted-actual)/np.abs(actual)
            modes[label] = dict(translation_cm=shift.tolist(), relative_vector_residual=rel.tolist(),
                                predicted_centroid_cm2=predicted.tolist(), relative_centroid_error=energy_rel.tolist(),
                                right_vectors_within_limit=bool((rel[:,1] <= RELATIVE_LIMIT).all()),
                                right_centroid_terms_within_limit=bool((energy_rel[:,1] <= RELATIVE_LIMIT).all()))
        directions = []
        for a,b in ((0,1),(0,2),(1,2)):
            directions.append(((observed[a]*observed[b]).sum(-1)/(norms[a]*norms[b])).tolist())
        results[case] = dict(source=source, within_case_cosines=directions,
                             cross_recording_mean_cosine=cross_cosine.tolist(), **modes)
    checks = {case: dict(cross_direction=row['cross_recording_mean_cosine'][1] >= COSINE_MIN,
                        fit=row['fit']['right_vectors_within_limit'] and row['fit']['right_centroid_terms_within_limit'],
                        transfer=row['transfer']['right_vectors_within_limit'] and row['transfer']['right_centroid_terms_within_limit'])
              for case,row in results.items()}
    return results, checks


def main():
    started = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v927')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    anchor = med.bound_json(state['result'])
    v926 = med.bound_json(state['source_state'])
    v925 = med.bound_json(v926['source_state'])
    v924 = med.bound_json(v925['source_state'])
    scored_state = med.bound_json(med.bound_json(v924['claim'])['scores'])
    v915 = v924
    for _ in range(9):
        v915 = med.bound_json(v915['source_state'])
    evidence = med.bound_json(v915['claim'])['evidence']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), contract=state['contract'],
        inherited_stops=[state['centroid_preflight_stop'], state['centroid_serialization_stop']],
        implementation=admission.digest(ROOT/'assets/c010_e9_full_history_wrist_centroid_alignment.py'),
        hypothesis='A single translation per wrist approximates all three right-wrist shifts and centroid terms in each recording and transfers without refitting.',
        thresholds=dict(right_cross_recording_cosine_min=COSINE_MIN, right_relative_residual_max=RELATIVE_LIMIT),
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
        alignment, checks = compare(rows, np)
        elapsed = time.monotonic()-started
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()), 'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_FULL_HISTORY_WRIST_CENTROID_ALIGNMENT', rows=rows,
            alignment=alignment, checks=checks, hypothesis_supported=all(all(row.values()) for row in checks.values()), seconds=round(elapsed, 3),
            quality_rows=0, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
