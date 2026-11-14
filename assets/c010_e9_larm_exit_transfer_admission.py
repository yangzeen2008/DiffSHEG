"""Audit the missing history angle and test the nearest open transfer contrast."""
import os
import time

from assets import c010_e9_real_warm_larm_exit_finite as finite
from assets import c010_e9_real_warm_larm_exit_vector_distance as vector


pair, med, joint, warm = finite.pair, finite.med, finite.joint, finite.warm
ROOT, CURRENT = finite.ROOT, finite.CURRENT
SOURCE = vector.OUT / 'final_state.json'
SOURCE_SHA = '4a6ebe88ab68eff14afbcca425046ee5b5ac192e876ea5410d8793f78a80f5de'
OUT = ROOT / 'logs/c010_fm_e9_larm_exit_finite_transfer_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_EXIT_FINITE_TRANSFER_ADMISSION'
LIMIT_SECONDS = 60


def evaluate(reference, factual, axis, coefficients, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    arm = names.index('LArm')
    dims = slice(3 * arm, 3 * arm + 3)
    scale = np.maximum(std, .01)
    entry, tail = slice(30, 33), slice(33, 35)

    def rot(motion, frames):
        return rotation.from_rotvec(motion[frames, dims].astype(np.float64) * scale[dims] + mean[dims])

    def apply(motion, frames, rotations):
        motion[frames, dims] = (rotations.as_rotvec() - mean[dims]) / scale[dims]

    relative = finite.relative_logs(reference, factual, mean, std, deps)
    axial = (relative @ axis)[:, None] * axis
    abrupt = factual.copy()
    apply(abrupt, entry, rot(reference, entry) * rotation.from_rotvec(relative - axial))
    terminal = (rot(factual, 32).inv() * rot(abrupt, 32)).as_rotvec()
    edited = abrupt.copy()
    apply(edited, tail, rot(factual, tail) * rotation.from_rotvec(coefficients[:, None] * terminal))
    for motion, expected in ((abrupt, {30, 31, 32}), (edited, {30, 31, 32, 33, 34})):
        frames, channels = np.nonzero(motion != factual)
        pair.require(set(frames.tolist()) == expected and np.all((channels >= dims.start) & (channels < dims.stop))
                     and motion.dtype == np.float32, 'Edit isolation in capture precision')
    nodes = [skeleton['joint_nodes'][names.index(n)] for n in ('LArm1', 'LHand', 'RHand')]
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)

    def measure(motion):
        physical, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](physical, face, metric.DT)
        local = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        aa = (motion[:, :141].astype(np.float64) * scale + mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        vectors = {n: np.diff(xyz, n=n, axis=0) / metric.DT**n for n in (1, 2, 3)}
        wrists = xyz[30:40, 1:]
        amplitude = 100 * np.sqrt(np.square(wrists[i] - wrists[j]).sum(-1).mean(0))
        return local, vectors, xyz, amplitude

    full_base, fact, stop, candidate = map(measure, (reference, factual, abrupt, edited))
    pair.require(np.array_equal(fact[2][:, 2], stop[2][:, 2]) and np.array_equal(fact[2][:, 2], candidate[2][:, 2])
                 and np.array_equal(stop[0][:3], candidate[0][:3]) and np.array_equal(fact[0][8:], candidate[0][8:]),
                 'Right wrist and local support')
    world = {}
    for n in (1, 2, 3):
        ref = fact[1][n]
        start = 30 - n
        delta = np.stack([row[1][n] - ref for row in (stop, candidate)])
        pair.require(not np.any(delta[:, :start]) and not np.any(delta[:, 35:]), 'Exact derivative support')
        changed = delta[:, start:35]
        energy = (2 * ref[start:35] * changed + changed**2).sum(-1)
        world[f'D{n}'] = dict(endpoints=list(range(30, 35+n)), energy_delta=energy.tolist(), vector_delta=changed.tolist(),
            exit_squared_distance=np.square(changed[:, 3:]).sum(axis=(1, 3)).tolist())
    local = np.stack([row[0] - fact[0] for row in (stop, candidate)])[:, :8]
    world_d3 = np.asarray(world['D3']['energy_delta'])[:, 3:, :2].transpose(0, 2, 1)
    d3 = np.concatenate((local[:, None, 3:8], world_d3), axis=1)
    positive = np.maximum(d3, 0)
    sums, peaks = positive.sum(axis=2), positive.max(axis=2)
    amps = np.stack([row[3] for row in (full_base, fact, stop, candidate)])
    recovery = amps[2, 0] - amps[1, 0]
    retention = float((amps[3, 0] - amps[1, 0]) / recovery) if abs(recovery) > 1e-9 else None
    checks = dict(angular_wrist_exit_sum_and_peak_drop=bool(np.all(sums[1, [0, 2]] < sums[0, [0, 2]])
        and np.all(peaks[1, [0, 2]] < peaks[0, [0, 2]])), elbow_exit_zero=bool(sums[1, 1] == 0),
        positive_amplitude_recovery_retained=bool(recovery > 1e-9 and retention >= .95))
    return dict(checks=checks, proxy_hypothesis_supported=all(checks.values()), axis_energy_fraction=float(np.square(axial).sum()/np.square(relative).sum()),
        d3_positive_sums=sums.tolist(), d3_positive_peaks=peaks.tolist(), local_d3_energy_delta=local.tolist(), world=world,
        wrist_rms_cm=amps.tolist(), retention=retention, added_pose_rad=(rot(factual, tail).inv()*rot(edited, tail)).magnitude().tolist())


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v888')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), exact_contrast='Same independent case and seed, fixed committed prefix and suffix draws, only right-arm warm history differs',
        proxy_case=oracle.transfer.CASE, proxy_contrast='Full own history versus full baseline history with the same committed prefix',
        hypothesis='The broader full-history proxy passes the frozen v887 D3 and amplitude directions without refitting the 04000 axis or dose.',
        controls=['full baseline history', 'full own history', 'axis removal with abrupt exit'], candidate_evaluations=1,
        costs=['world D1/D2/D3 support, pose edit, bilateral wrist RMS and expression invariant', 'original target and perceptual outcomes unknown'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, provenance, invariance or time failure. Retain STOP.'))
    try:
        for key in finite.INHERITED:
            pair.read_bound(state[key])
        states = {888: state}
        for version in range(887, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        history = states[845]
        right = med.bound_json(history['right_history_receipt'])
        history_claim = med.bound_json(history['claim'])
        pair.require(history['complete_new_captures'] == 1 and right['arm'] == 'right_history'
                     and right['case'] == history_claim['case'] == pair.CASE and right['fields'] == 600
                     and history_claim['right_channels'] == [9, 21], 'Only completed partitioned history arm in scope')
        pair.require(med.bound_json(state['deferred_complement'])['carried_right'] == history['right_history_capture'], 'Same carried right angle')
        base_generation = med.bound_json(states[835]['generation'])['receipts']
        own_generation = med.bound_json(states[838]['generation'])['receipts']
        pair.require({x['arm'] for x in base_generation + own_generation} == {'baseline', 'reverse_tail_pose', 'rhand_only'}
                     and all(x['case'] == oracle.transfer.CASE for x in base_generation + own_generation), '03000 open generation provenance')
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        base, own, _ = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                       med.current_run.OUT, states[838]['generation'], np)
        reference = np.concatenate((own[:30], base[30:]), axis=0)
        saved_oracle = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        pair.require(np.array_equal(reference, saved_oracle) and np.array_equal(reference[:, 141:], own[:, 141:]), 'Bound v839 oracle and face')
        audit = med.bound_json(history['partial_target_free'])
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        source = med.bound_json(oracle.transfer.SOURCE)
        skeleton = metric._source(source, deps['names'], np)
        axis = np.asarray(med.bound_json(states[881]['result'])['axis'])
        coefficients = np.asarray(med.bound_json(states[887]['result'])['coefficients'])
        result = evaluate(reference, own, axis, coefficients, skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-start <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_EXIT_FINITE_TRANSFER_ADMISSION', **result,
            exact_independent_pairs_in_open_receipts=0, exact_transfer='UNKNOWN', factual_right_case=right['case'],
            proxy_case=oracle.transfer.CASE, coefficients=coefficients.tolist(), axis=axis.tolist(), seconds=round(time.monotonic()-start, 3),
            quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
