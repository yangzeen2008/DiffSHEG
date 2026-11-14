"""Explain the frozen three-frame transfer loss using open wrist-pair geometry."""
import os
import time

from assets import c010_e9_larm_proxy_frame_allocation_stress as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT/'final_state.json'
SOURCE_SHA = '9b46d482601177f1b6e18c7fb6eb6ec105724b672b1fc96365ff832c06f4046e'
OUT = ROOT/'logs/c010_fm_e9_larm_transfer_amplitude_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_FRAME_ALLOCATION_TRANSFER_AMPLITUDE_MECHANISM'
LIMIT = 60
STEPS = (.01, .005)


def geometry(baseline, factual, axis, origin, weights, anchor, skeleton, mean, std, deps):
    np, rotation, names = (deps[key] for key in ('np', 'Rotation', 'names'))
    arm = names.index('LArm')
    dims, entry = slice(3*arm, 3*arm+3), slice(30, 33)
    scale = np.maximum(std, .01)
    delta = prior.relative_logs(baseline, factual, mean, std, deps)
    axial = (delta @ axis)[:, None]*axis
    residual = delta-axial
    base_rot = rotation.from_rotvec(baseline[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    nodes = [skeleton['joint_nodes'][names.index(key)] for key in ('LHand', 'RHand')]
    i, j = np.triu_indices(10, 1)

    def positions(coefficients, dtype):
        motion = factual[30:40].astype(dtype, copy=True)
        edited = base_rot*rotation.from_rotvec(residual+coefficients[:, None]*axial)
        motion[:3, dims] = (edited.as_rotvec()-mean[dims])/scale[dims]
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(10, 47, 3)
        return 100*deps['fk'](aa, skeleton)[2][:, nodes]

    def pairs(xyz):
        return xyz[i, 0]-xyz[j, 0]

    initial, final = (positions(w, np.float32) for w in (origin, weights))
    pair.require(np.array_equal(initial[:, 1], final[:, 1]) and np.array_equal(initial[3:], final[3:]), 'Right wrist and later positions')
    raw = pairs(initial)
    shifted = pairs(final)
    rms = np.sqrt(np.square(raw).sum(1).mean())
    final_rms = np.sqrt(np.square(shifted).sum(1).mean())
    pair.require(np.allclose([rms, final_rms], anchor, rtol=0, atol=2e-9), 'Saved finite amplitudes')
    exact_delta = final_rms-rms
    exact_energy = (np.square(shifted)-np.square(raw)).sum(1)
    d = shifted-raw
    cross = 2*(raw*d).sum(1)
    square = np.square(d).sum(1)
    pair.require(np.allclose(exact_energy, cross+square, rtol=1e-9, atol=1e-10), 'Exact finite pair identity')
    at_origin = pairs(positions(origin, np.float64))
    continuous_rms = np.sqrt(np.square(at_origin).sum(1).mean())
    gradients = []
    for h in STEPS:
        differential = [(pairs(positions(origin+h*unit, np.float64))-pairs(positions(origin-h*unit, np.float64)))/(2*h)
                        for unit in np.eye(3)]
        gradients.append(np.stack([2*(at_origin*row).sum(1) for row in differential], axis=1))
    coarse, fine = gradients
    pair.require(np.allclose(coarse, fine, rtol=1e-6, atol=1e-7), 'Two-step pair derivative agreement')
    coefficient_delta = weights-origin
    gradient = fine.mean(0)/(2*continuous_rms)
    pair_prediction = fine @ coefficient_delta
    predicted = float(gradient @ coefficient_delta)
    partitions = dict(early=j < 3, between=(i < 3) & (j >= 3), late=i >= 3)
    totals = {key: {name: float(row[mask].sum()/45) for name, mask in partitions.items()}
              for key, row in dict(exact=exact_energy, cross=cross, square=square, predicted=pair_prediction).items()}
    by_frame = []
    for frame in range(3):
        others = (i == frame) & (j >= 3)
        by_frame.append(dict(frame=frame+30, linear_rms_contribution=float(gradient[frame]*coefficient_delta[frame]),
            cross_group_squared_amplitude_change=float(exact_energy[others].sum()/45)))
    return dict(gradient_cm=gradient.tolist(), initial_rms_cm=float(rms), final_rms_cm=float(final_rms), actual_delta_cm=float(exact_delta),
        predicted_delta_cm=predicted, residual_cm=float(exact_delta-predicted), pair_partitions_cm2=totals, by_frame=by_frame,
        all_pairs=dict(frame_indices=list(zip((i+30).tolist(), (j+30).tolist())), exact_energy_cm2=exact_energy.tolist(),
                       gradient_cm2=fine.tolist(), predicted_energy_cm2=pair_prediction.tolist()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v897')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), cases=['03000/1234', '04000/1234'], steps=STEPS, probes=24,
        controls=['v892 uniform weights', 'v894 frozen three-frame weights'], pairs_per_case=45,
        hypothesis='04000 first-order gradient predicts the negative frozen change within 10% relative error, and cross-group pairs account for more than half the signed finite loss.',
        costs=['bilateral amplitude and fixed suffix', 'all pair linear and finite differences', 'v894/v897 original D1/D2/D3 and posture costs retained'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, numerical agreement, saved amplitude or time failure. Preserve STOP.'))
    try:
        for key in prior.finite.INHERITED:
            pair.read_bound(state[key])
        states = {897: state}
        for version in range(896, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        old, own, _ = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                      med.current_run.OUT, states[838]['generation'], np)
        proxy = np.concatenate((own[:30], old[30:]), axis=0)
        saved = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, committed, _ = oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                               med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((committed[:30], base[30:]), axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(np.array_equal(proxy, saved) and audit['capture'] == receipt, 'Open capture bindings')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        axis = np.asarray(med.bound_json(states[881]['result'])['axis'])
        finite = med.bound_json(states[894]['result'])
        root = med.bound_json(states[892]['result'])
        stress = med.bound_json(state['result'])
        origin, weights = np.full(3, root['fraction_retained']), np.asarray(finite['weights'])
        rows = {}
        for case, reference, observation, source, anchor in (
            ('03000', proxy, own, oracle.transfer.SOURCE, [finite['profiles'][name]['wrist_rms_cm'][0] for name in ('root', 'candidate')]),
            ('04000', baseline, factual, info['proposed_contract']['source_binding'], [stress['rows'][name]['wrist_rms_cm'][0] for name in ('uniform', 'three')]),
        ):
            skeleton = metric._source(med.bound_json(source), deps['names'], np)
            rows[case] = geometry(reference, observation, axis, origin, weights, anchor, skeleton, mean, std, deps)
        g0, g1 = (np.asarray(rows[case]['gradient_cm']) for case in ('03000', '04000'))
        prior_gradient = med.bound_json(states[893]['result'])['gradient']['amplitude'][0]
        pair.require(np.allclose(g0, prior_gradient, rtol=1e-6, atol=1e-9), 'v893 gradient replay')
        row = rows['04000']
        totals = row['pair_partitions_cm2']['exact']
        checks = dict(negative_prediction=row['predicted_delta_cm'] < 0 and row['actual_delta_cm'] < 0,
                      error_at_most_ten_percent=abs(row['residual_cm']) <= .1*abs(row['actual_delta_cm']),
                      majority_cross_group=totals['between'] < .5*sum(totals.values()))
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_FRAME_ALLOCATION_TRANSFER_AMPLITUDE_MECHANISM', rows=rows,
            gradient_cosine=float(g0@g1/(np.linalg.norm(g0)*np.linalg.norm(g1))), checks=checks, hypothesis_supported=all(checks.values()),
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
