"""Apply the frozen 03000 coefficients to the open 04000 history contrast."""
import os
import time

from assets import c010_e9_real_warm_larm_exit_finite as finite
from assets import c010_e9_larm_proxy_seam_tradeoff as prior
from assets.c010_e9_real_warm_larm_direction import relative_logs


pair, med, joint, warm = finite.pair, finite.med, finite.joint, finite.warm
ROOT, CURRENT = finite.ROOT, finite.CURRENT
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_frame_allocation_stress_LOCAL_20261113_v1'
SOURCE_SHA = 'a14e309ef017802222491478d6a2d7387d750f3ef92347e6338d35bad69e5292'
UNIT = 'C010_FM_E9_LARM_PROXY_FRAME_ALLOCATION_FACTUAL_STRESS'
LIMIT = 60


def analyze(baseline, factual, axis, uniform, three, old, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    index = names.index('LArm')
    dims, entry = slice(3*index, 3*index+3), slice(30, 33)
    scale = np.maximum(std, .01)
    delta = relative_logs(baseline, factual, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis['local_relative_logs'][0])), 'Bound v881 relative rotations')
    direction = np.asarray(axis['axis'])
    axial = (delta @ direction)[:, None]*direction
    residual = delta-axial
    base_rot = rotation.from_rotvec(baseline[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    fact_rot = rotation.from_rotvec(factual[entry, dims].astype(np.float64)*scale[dims]+mean[dims])

    def edit(weights):
        motion = factual.copy()
        value = base_rot*rotation.from_rotvec(residual+np.asarray(weights)[:, None]*axial)
        motion[entry, dims] = (value.as_rotvec()-mean[dims])/scale[dims]
        frames, channels = np.nonzero(motion != factual)
        pair.require(motion.dtype == np.float32 and set(frames.tolist()) == {30, 31, 32}
                     and np.all((channels >= dims.start) & (channels < dims.stop)), 'Float32 isolated edit')
        return motion

    motions = dict(baseline=baseline, factual=factual, removed=edit([0.]*3), uniform=edit([uniform]*3), three=edit(three))
    nodes = [skeleton['joint_nodes'][names.index(n)] for n in ('LArm1', 'LHand', 'RHand')]
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)
    xyzs, rows, derivatives = {}, {}, {}
    for key, motion in motions.items():
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        xyzs[key] = xyz
        wrist = xyz[30:40, 1:]
        amp = 100*np.sqrt(np.square(wrist[i]-wrist[j]).sum(-1).mean(0))
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        d3 = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        derivatives[key] = [np.diff(xyz, n=n, axis=0)/metric.DT**n for n in (1, 2, 3)]
        pose = rotation.from_rotvec(motion[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
        rows[key] = dict(wrist_rms_cm=amp.tolist(), local_d3=d3.tolist(), seam=float(d3[:3].mean()),
            seam_angle_rad=float(torch.linalg.vector_norm(angular[0][0, 2, arms], dim=-1).max()*metric.DT),
            pose_from_factual_rad=(fact_rot.inv()*pose).magnitude().tolist())
    for key, name in (('baseline', 'baseline_history'), ('factual', 'right_history'), ('removed', 'remove_axis')):
        ref = old['rows'][name]
        pair.require(np.allclose(rows[key]['wrist_rms_cm'], [ref['left_wrist_rms_cm'], ref['right_wrist_rms_cm']], rtol=0, atol=2e-9)
                     and np.allclose(rows[key]['local_d3'][:10], ref['left_warm_d3'], rtol=1e-12, atol=1e-8), 'v882 physical anchor')
    costs = {}
    for name in ('removed', 'uniform', 'three'):
        pair.require(np.array_equal(xyzs[name][:, 2], xyzs['factual'][:, 2])
                     and np.array_equal(xyzs[name][33:], xyzs['factual'][33:])
                     and rows[name]['local_d3'][6:] == rows['factual']['local_d3'][6:], 'Right wrist and exact suffix')
        costs[name] = {}
        for reference in ('baseline', 'factual'):
            d3 = np.asarray(rows[name]['local_d3'])-np.asarray(rows[reference]['local_d3'])
            data = dict(local_d3_delta=d3.tolist(), local_exit_positive_sum=float(np.maximum(d3[3:6], 0).sum()),
                        local_exit_positive_peak=float(np.maximum(d3[3:6], 0).max()))
            for n, (values, ref) in enumerate(zip(derivatives[name], derivatives[reference]), start=1):
                delta_v = values-ref
                if reference == 'factual':
                    pair.require(not np.any(delta_v[:30-n]) and not np.any(delta_v[33:]), 'Exact world derivative support')
                energy = (2*ref*delta_v+delta_v**2).sum(-1)
                positive = np.maximum(energy[33-n:36-n], 0)
                data[f'D{n}'] = dict(first_endpoint=n, vector_delta=delta_v.tolist(), energy_delta=energy.tolist(),
                    exit_positive_sums=positive.sum(0).tolist(), exit_positive_peaks=positive.max(0).tolist())
            costs[name][reference] = data
    base_amp = rows['baseline']['wrist_rms_cm'][0]
    fact_amp = rows['factual']['wrist_rms_cm'][0]
    fact_seam = rows['factual']['seam']
    retained = {key: dict(amplitude=(rows[key]['wrist_rms_cm'][0]-fact_amp)/(rows['removed']['wrist_rms_cm'][0]-fact_amp),
                          seam=(fact_seam-rows[key]['seam'])/(fact_seam-rows['removed']['seam']),
                          baseline_amplitude_error=abs(rows[key]['wrist_rms_cm'][0]-base_amp)) for key in ('uniform', 'three')}
    old, new = (costs[name]['factual'] for name in ('uniform', 'three'))
    checks = dict(amplitude_recovery_retained=retained['three']['amplitude'] >= .25,
        seam_reduction_retained=retained['three']['seam'] >= .25,
        amplitude_no_farther_from_baseline=retained['three']['baseline_amplitude_error'] <= retained['uniform']['baseline_amplitude_error'],
        seam_no_larger=rows['three']['seam'] <= rows['uniform']['seam'])
    for measure in ('sum', 'peak'):
        checks[f'local_exit_{measure}_no_larger'] = new[f'local_exit_positive_{measure}'] <= old[f'local_exit_positive_{measure}']
        for index, name in enumerate(('elbow', 'wrist')):
            key = f'exit_positive_{measure}s'
            checks[f'{name}_exit_{measure}_no_larger'] = new['D3'][key][index] <= old['D3'][key][index]
    return dict(rows=rows, costs=costs, retention=retained, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(prior.OUT/'final_state.json') == SOURCE_SHA, 'Frozen v896')
    state = joint.read(prior.OUT/'final_state.json')
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    states = {896: state}
    for version in range(895, 891, -1):
        states[version] = med.bound_json(states[version+1]['source_state'])
    weights = med.bound_json(states[894]['result'])['weights']
    uniform = med.bound_json(states[892]['result'])['fraction_retained']
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, samples=1, frames=[30, 31, 32], weights=weights,
        uniform=uniform, controls=['baseline full history', 'factual right history', 'complete axial removal', '03000 uniform'],
        hypothesis='03000 three-frame weights retain >=25% of full removal amplitude and seam recovery on 04000, and do not worsen amplitude error, seam D3 or local/elbow/wrist D3 exit positive sums and peaks versus 03000 uniform.',
        costs=['both wrist amplitudes, LArm rotation and seam angle, local D3, world D1/D2/D3 vectors and energies against both references', 'face and right wrist invariants'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, physical parity, invariance or time failure. Preserve STOP.'))
    try:
        for key in finite.INHERITED:
            pair.read_bound(state[key])
        for version in range(891, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt and np.array_equal(factual[:, 141:], baseline[:, 141:]), 'Bound factual capture and expression')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'],sha256=row['sha256'],bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(baseline, factual, med.bound_json(states[881]['result']), uniform, weights, med.bound_json(states[882]['result']),
                         skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_PROXY_FRAME_ALLOCATION_FACTUAL_STRESS', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
