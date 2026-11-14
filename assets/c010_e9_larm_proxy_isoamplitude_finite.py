"""Verify one float32 step along the v893 equal-amplitude direction."""
import os
import time

from assets import c010_e9_larm_proxy_isoamplitude as prior
from assets.c010_e9_real_warm_larm_direction import relative_logs


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'd4d788131aa8b887927d2f34e341afd5282ae96d88e7db44ee353df346cdaea9'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_isoamplitude_finite_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_ISOAMPLITUDE_FINITE_CHECK'
DOSE = .04
OFFSET_LIMIT = .001
BISECTIONS = 16
LIMIT = 60


def analyze(reference, factual, axis, root_record, direction_record, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    arm = names.index('LArm')
    dims, entry = slice(3*arm, 3*arm+3), slice(30, 33)
    scale = np.maximum(std, .01)
    delta = relative_logs(reference, factual, mean, std, deps)
    axial = (delta @ axis)[:, None]*axis
    residual = delta-axial
    base_rot = rotation.from_rotvec(reference[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    fact_rot = rotation.from_rotvec(factual[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    nodes = [skeleton['joint_nodes'][names.index(n)] for n in ('LArm1', 'LHand', 'RHand')]
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)
    origin = np.asarray(direction_record['root_fraction'])
    direction = np.asarray(direction_record['joint_direction']['direction'])
    predicted = origin + DOSE*direction
    levels = np.asarray(direction_record['exit_d3_levels'])
    slopes = np.asarray(direction_record['joint_direction']['exit_d3_endpoints'])
    changes_sign = levels*slopes < 0
    margin = float(np.min(-levels[changes_sign]/slopes[changes_sign]))
    pair.require(DOSE < margin/2 and np.all(predicted > OFFSET_LIMIT) and np.all(predicted < 1-OFFSET_LIMIT),
                 'Frozen dose within first-order headroom and coefficient box')

    def edit(weights):
        motion = factual.copy()
        value = base_rot * rotation.from_rotvec(residual + weights[:, None]*axial)
        motion[entry, dims] = (value.as_rotvec()-mean[dims])/scale[dims]
        return motion

    def fk(motion):
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(len(motion), 47, 3)
        return deps['fk'](aa, skeleton)[2][:, nodes]

    def amplitude(wrists):
        return 100*np.sqrt(np.square(wrists[i]-wrists[j]).sum(-1).mean(0))

    def probe(offset):
        return float(amplitude(fk(edit(predicted+offset)[30:40])[:, 1]))

    target = root_record['reference_amplitude_cm']
    bracket = [-OFFSET_LIMIT, OFFSET_LIMIT]
    trace = [[x, probe(x)] for x in (*bracket, 0.)]
    pair.require(trace[0][1] > target > trace[1][1], 'Fixed amplitude bracket')
    for _ in range(BISECTIONS):
        middle = sum(bracket)/2
        reading = probe(middle)
        trace.append([middle, reading])
        bracket[int(reading < target)] = middle
    offset, _ = min(trace, key=lambda item: abs(item[1]-target))
    weights = predicted+offset
    candidate = edit(weights)
    root_motion = edit(origin)
    frames, channels = np.nonzero(candidate != factual)
    pair.require(candidate.dtype == np.float32 and set(frames.tolist()) == {30, 31, 32}
                 and np.all((channels >= dims.start) & (channels < dims.stop)), 'Float32 isolated LArm edit')

    def measure(motion):
        xyz = fk(motion)
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        pose = rotation.from_rotvec(motion[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
        local = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        return dict(xyz=xyz, local=local, amplitude=amplitude(xyz[30:40, 1:]),
            seam=float(local[:3].mean()), max_seam_angle=float(torch.linalg.vector_norm(angular[0][0, 2, arms], dim=-1).max()*metric.DT),
            pose=(fact_rot.inv()*pose).magnitude(), world=[np.diff(xyz, n=n, axis=0)/metric.DT**n for n in (1, 2, 3)])

    readings = {name: measure(motion) for name, motion in dict(reference=reference, factual=factual, root=root_motion, candidate=candidate).items()}
    fact, root, new = (readings[k] for k in ('factual', 'root', 'candidate'))
    expected = root_record['profiles']['partial']
    pair.require(np.allclose(root['amplitude'], expected['wrist_rms_cm'], atol=2e-9, rtol=0)
                 and abs(root['seam']-expected['left_seam_d3']) < 1e-8, 'Exact v892 origin')
    pair.require(np.array_equal(new['xyz'][:, 2], fact['xyz'][:, 2]) and np.array_equal(new['xyz'][33:], fact['xyz'][33:])
                 and np.array_equal(new['local'][6:], fact['local'][6:]), 'Right wrist and unedited suffix')
    costs = {}
    for baseline in ('factual', 'reference'):
        control = readings[baseline]
        costs[baseline] = {}
        for key in ('root', 'candidate'):
            row = readings[key]
            local = row['local']-control['local']
            record = dict(local_d3_delta=local.tolist())
            for n, (values, ref) in enumerate(zip(row['world'], control['world']), start=1):
                change = values-ref
                if baseline == 'factual':
                    pair.require(not np.any(change[:30-n]) and not np.any(change[33:]), 'Exact world derivative support')
                energy = (2*ref*change+change**2).sum(-1)
                record[f'D{n}'] = dict(first_endpoint=n, energy_delta=energy.tolist(), vector_delta=change.tolist(),
                    positive_exit_sums=np.maximum(energy[33-n:36-n], 0).sum(0).tolist())
            exits = np.column_stack((local[3:6], np.asarray(record['D3']['energy_delta'])[30:33, :2])).T
            positive = np.maximum(exits, 0)
            record.update(exit_d3_excess=exits.tolist(), exit_d3_sums=positive.sum(1).tolist(), exit_d3_peaks=positive.max(1).tolist())
            costs[baseline][key] = record
    root_cost, new_cost = (costs['factual'][k] for k in ('root', 'candidate'))
    pair.require(np.allclose(root_cost['exit_d3_excess'], levels, rtol=1e-9, atol=1e-8), 'v893 exit levels')
    full_gain = fact['seam']-root_record['profiles']['removed']['left_seam_d3']
    retained = (fact['seam']-new['seam'])/full_gain
    checks = dict(amplitude_match=bool(abs(new['amplitude'][0]-target) <= 1e-6), seam_gain_retained=bool(retained >= .25),
        exit_sums_decrease=all(x < y for x, y in zip(new_cost['exit_d3_sums'], root_cost['exit_d3_sums'])),
        exit_peaks_decrease=all(x < y for x, y in zip(new_cost['exit_d3_peaks'], root_cost['exit_d3_peaks'])))
    profiles = {key: dict(wrist_rms_cm=row['amplitude'].tolist(), left_seam_d3=row['seam'], max_seam_angle_rad=row['max_seam_angle'],
                          larm_pose_from_factual_rad=row['pose'].tolist()) for key, row in readings.items()}
    return dict(checks=checks, hypothesis_supported=all(checks.values()), dose=DOSE, headroom=margin, predicted_weights=predicted.tolist(),
                weights=weights.tolist(), shared_offset=offset, amplitude_probes=trace, profiles=profiles, costs=costs, seam_gain_retained=float(retained))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v893')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=oracle.transfer.CASE, samples=1, frames=[30, 31, 32],
        controls=['complete baseline history', 'complete own history', 'v892 uniform root'], dose=DOSE, dose_basis='Less than half the smallest v893 exit sign-crossing estimate',
        projection='Common coefficient offset in [-0.001, 0.001], 16 bisections, closest of 19 float32 amplitude probes',
        hypothesis='Match v892 reference within 1e-6 cm, retain >=25% of full removal seam D3 benefit, and strictly reduce all three exit D3 positive sums and peaks versus the uniform root.',
        costs=['world D1/D2/D3 vectors and energy deltas against both references', 'left angular D3, pose and seam angle', 'bilateral amplitude and face invariants'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, bracket, support, numerical identity or time failure. Preserve STOP, no automatic retry.'))
    try:
        for key in prior.prior.INHERITED:
            pair.read_bound(state[key])
        states = {893: state}
        for version in range(892, 834, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        base, own, _ = oracle.load_pair(pair.admission(), oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                       med.current_run.OUT, states[838]['generation'], np)
        reference = np.concatenate((own[:30], base[30:]), axis=0)
        saved = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        pair.require(np.array_equal(reference, saved) and np.array_equal(reference[:, 141:], own[:, 141:]), 'Bound oracle and face')
        audit = med.bound_json(states[845]['partial_target_free'])
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(oracle.transfer.SOURCE), deps['names'], np)
        axis = np.asarray(med.bound_json(states[889]['result'])['axis'])
        result = analyze(reference, own, axis, med.bound_json(states[892]['result']), med.bound_json(state['result']), skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_PROXY_ISOAMPLITUDE_FINITE_CHECK', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
