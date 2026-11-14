"""Separate the position tangent and centroid gap in the v898 amplitude derivative."""
import os
import time

from assets import c010_e9_larm_transfer_amplitude as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'd553bd1e6efd1deb8ec9408faf4fbaf8e9a36065c9e63c457af1cab07aeaa262'
OUT = ROOT / 'logs/c010_fm_e9_larm_transfer_tangent_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_TRANSFER_AMPLITUDE_TANGENT_GEOMETRY'
LIMIT = 60


def geometry(baseline, factual, axis, fraction, anchor, skeleton, mean, std, deps):
    np, rotation, names = (deps[key] for key in ('np', 'Rotation', 'names'))
    index = names.index('LArm')
    dims, entry = slice(3*index, 3*index+3), slice(30, 33)
    scale = np.maximum(std, .01)
    relative = prior.prior.relative_logs(baseline, factual, mean, std, deps)
    axial = (relative @ axis)[:, None] * axis
    residual = relative-axial
    base_rot = rotation.from_rotvec(baseline[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    nodes = [skeleton['joint_nodes'][names.index(key)] for key in ('LHand', 'RHand')]
    origin = np.full(3, fraction)

    def positions(weights):
        motion = factual[30:40].astype(np.float64)
        edited = base_rot * rotation.from_rotvec(residual+weights[:, None]*axial)
        motion[:3, dims] = (edited.as_rotvec()-mean[dims])/scale[dims]
        aa = (motion[:, :141]*scale+mean).reshape(10, 47, 3)
        return 100*deps['fk'](aa, skeleton)[2][:, nodes]

    xyz = positions(origin)
    i, j = np.triu_indices(10, 1)
    rms = np.sqrt(np.square(xyz[i, 0]-xyz[j, 0]).sum(1).mean())
    estimates = []
    for h in prior.STEPS:
        rows = []
        for k, unit in enumerate(np.eye(3)):
            plus, minus = positions(origin+h*unit), positions(origin-h*unit)
            outside = np.arange(10) != k
            pair.require(np.array_equal(plus[outside], xyz[outside]) and np.array_equal(minus[outside], xyz[outside])
                         and np.array_equal(plus[:, 1], xyz[:, 1]) and np.array_equal(minus[:, 1], xyz[:, 1]), 'Exact frame and right wrist support')
            rows.append((plus[k, 0]-minus[k, 0])/(2*h))
        estimates.append(np.asarray(rows))
    coarse, tangent = estimates
    pair.require(np.allclose(coarse, tangent, rtol=1e-6, atol=1e-9), 'Two-step position derivative agreement')
    gap = (10*xyz[:3, 0]-xyz[:, 0].sum(0))/9
    grad = (gap*tangent).sum(1)/(5*rms)
    pair.require(np.allclose(grad, anchor['gradient_cm'], rtol=1e-7, atol=1e-9), 'v898 derivative reconstructed')
    return dict(rms_cm=float(rms), centroid_gap_cm=gap.tolist(), wrist_tangent_cm=tangent.tolist(),
                gradient_cm=grad.tolist(), tangent_disagreement=float(np.abs(coarse-tangent).max()),
                left_wrist_positions_cm=xyz[:, 0].tolist())


def exchange(rows, np):
    cases = ('03000', '04000')
    gap = {case: np.asarray(rows[case]['centroid_gap_cm']) for case in cases}
    tangent = {case: np.asarray(rows[case]['wrist_tangent_cm']) for case in cases}
    by_frame = []
    for k in range(3):
        data = {}
        for a in cases:
            for b in cases:
                g, t = gap[a][k], tangent[b][k]
                dot = float(g @ t)
                pair.require(np.linalg.norm(g)*np.linalg.norm(t) > 1e-10, 'Resolved geometry')
                data[f'{a}_{b}'] = dict(dot_cm2=dot, cosine=float(dot/(np.linalg.norm(g)*np.linalg.norm(t))),
                                        derivative_at_04000_rms_cm=dot/(5*rows['04000']['rms_cm']))
        orig, other = (data[key]['dot_cm2'] for key in ('04000_04000', '03000_03000'))
        gap_only, tangent_only = (data[key]['dot_cm2'] for key in ('03000_04000', '04000_03000'))
        interaction = other-gap_only-tangent_only+orig
        by_frame.append(dict(frame=k+30, cells=data, gap_change=gap_only-orig, tangent_change=tangent_only-orig,
                             interaction=interaction, total_change=other-orig))
    first = by_frame[0]['cells']
    checks = dict(gap_alone_reverses=first['03000_04000']['dot_cm2'] < 0,
                  tangent_alone_does_not_reverse=first['04000_03000']['dot_cm2'] > 0)
    return dict(rows=rows, by_frame=by_frame, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v898')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), cases=['03000/1234', '04000/1234'], frames=[30, 31, 32],
        steps=prior.STEPS, probes=24, controls='Two measured factors, four algebraic cross-products per frame; 04000 positive denominator fixed for sign test',
        hypothesis='Replacing only 04000 frame-30 centroid gap by the 03000 gap reverses the positive derivative, while replacing only the tangent does not.',
        costs=['Framewise gap, tangent, signed products, cosines and interactions', 'Original v894 and v897 full-support costs carried, no new motion intervention'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, exact support, numerical parity or time failure. Preserve STOP.'))
    try:
        for key in prior.prior.finite.INHERITED:
            pair.read_bound(state[key])
        states = {898: state}
        for version in range(897, 832, -1):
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
        fraction = med.bound_json(states[892]['result'])['fraction_retained']
        anchor = med.bound_json(state['result'])['rows']
        rows = {}
        for case, ref, obs, source in (('03000', proxy, own, oracle.transfer.SOURCE),
                                       ('04000', baseline, factual, info['proposed_contract']['source_binding'])):
            skeleton = metric._source(med.bound_json(source), deps['names'], np)
            rows[case] = geometry(ref, obs, axis, fraction, anchor[case], skeleton, mean, std, deps)
        result = exchange(rows, np)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_TRANSFER_AMPLITUDE_TANGENT_GEOMETRY', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
