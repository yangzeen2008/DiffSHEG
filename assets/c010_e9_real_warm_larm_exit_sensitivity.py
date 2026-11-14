"""First-order feasibility of local and Cartesian exit D3 on the open capture."""
import itertools
import os
import time

from assets import c010_e9_real_warm_larm_exit_world as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'b2b3e937352c291abe0fcb4c61fa10d22c279a490f127c975f9ec0211fedb157'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_sensitivity_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_POSITION_ANGULAR_SENSITIVITY'
STEPS = (.01, .005)
LIMIT_SECONDS = 60
RELATIVE_TOL = 1e-6


def margin_search(inequalities, np):
    """Maximize a common margin for strict rows within |x_i| <= 1."""
    rows = []
    for vector, strict in inequalities:
        length = np.linalg.norm(vector)
        if length > 1e-10:
            rows.append(([*list(vector / length), float(strict)], 0.))
        elif strict:
            rows.append(([0., 0., 1.], 0.))
    for x, y, t in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        rows.append(([x, y, t], 1.))
    matrix = np.asarray([row[0] for row in rows])
    bounds = np.asarray([row[1] for row in rows])
    best = np.zeros(3)
    for indices in itertools.combinations(range(len(rows)), 3):
        section = list(indices)
        a = matrix[section]
        if abs(np.linalg.det(a)) < 1e-12:
            continue
        point = np.linalg.solve(a, bounds[section])
        if point[2] > best[2] and np.all(matrix @ point <= bounds + 1e-10):
            best = point
    return best


def inequality_rows(abrupt_excess, gradient, np):
    """Linear pieces of the directional derivatives of sum and peak excess."""
    inequalities = []
    for index, (level, jacobian) in enumerate(zip(abrupt_excess, gradient)):
        if index == 1:
            # At zero elbow excess, both summaries stay zero to first order
            # exactly when every zero endpoint has nonpositive derivative.
            pair.require(np.all(level <= 0), 'Abrupt elbow zero excess')
            inequalities.extend((row, False) for row in jacobian[level == 0])
            continue
        positive, zero = level > 0, level == 0
        pair.require(positive.any(), 'Angular and wrist positive excess')
        base = jacobian[positive].sum(axis=0)
        for mask in itertools.product((False, True), repeat=int(zero.sum())):
            inequalities.append((base + jacobian[zero][list(mask)].sum(axis=0), True))
        inequalities.extend((row, True) for row in jacobian[level == level.max()])
    return inequalities


def analyze(baseline, factual, axis_record, angular_anchor, world_anchor, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[key] for key in ('np', 'torch', 'names', 'Rotation'))
    larm = names.index('LArm')
    dims = slice(3 * larm, 3 * larm + 3)
    scale = np.maximum(std, .01)
    axis = np.asarray(axis_record['axis'])
    delta = prior.prior.prior.prior.prior.relative_logs(baseline, factual, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis_record['local_relative_logs'][0])), 'Frozen relative logs')

    def rotations(motion, frames):
        return rotation.from_rotvec(motion[frames, dims].astype(np.float64) * scale[dims] + mean[dims])

    abrupt = factual.copy()
    entry = slice(30, 33)
    removed = rotations(baseline, entry) * rotation.from_rotvec(delta - (delta @ axis)[:, None] * axis)
    abrupt[entry, dims] = (removed.as_rotvec() - mean[dims]) / scale[dims]
    terminal = (rotations(factual, 32).inv() * rotations(abrupt, 32)).as_rotvec()
    pair.require(np.array_equal(terminal, np.asarray(angular_anchor['terminal_tangent_rad'])), 'v884 tangent')
    tail = slice(33, 35)
    tail_rotations = rotations(factual, tail)
    arms = list(deps['groups'](names)[0]['left_arm'])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LArm1', 'LHand', 'RHand')]
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)

    def metrics(motion):
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        local = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        aa = (motion[:, :141].astype(np.float64) * scale + mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        world = [np.square(np.diff(xyz, n=n, axis=0) / metric.DT**n).sum(-1)
                 for n in (1, 2, 3)]
        d3 = np.vstack((local[3:8], world[2][30:35, :2].T))
        wrist = xyz[30:40, 1:]
        amplitude = 100 * np.sqrt(np.square(wrist[i] - wrist[j]).sum(-1).mean(0))
        return d3, world, amplitude, xyz

    factual_d3, _, _, _ = metrics(factual)
    abrupt_d3, abrupt_world, abrupt_amp, abrupt_xyz = metrics(abrupt)
    excess = abrupt_d3 - factual_d3
    world_exit = np.asarray(world_anchor['rows']['D3']['abrupt']['energy_delta'])[3:8, 2:4].T
    pair.require(np.allclose(excess[0], angular_anchor['abrupt_exit_delta'], rtol=1e-12, atol=1e-8)
                 and np.allclose(excess[1:], world_exit, rtol=1e-12, atol=1e-8), 'v884/v885 anchors')

    def evaluate(coefficients):
        perturbed = abrupt.astype(np.float64)
        edited = tail_rotations * rotation.from_rotvec(coefficients[:, None] * terminal)
        perturbed[tail, dims] = (edited.as_rotvec() - mean[dims]) / scale[dims]
        values = metrics(perturbed)
        pair.require(np.array_equal(values[3][:, 2], abrupt_xyz[:, 2]), 'Right wrist invariant')
        return values[:3]

    derivatives = []
    for step in STEPS:
        pairs = [(evaluate(step * direction), evaluate(-step * direction)) for direction in np.eye(2)]
        derivatives.append(dict(d3=np.stack([(p[0] - m[0]) / (2 * step) for p, m in pairs], axis=-1),
            world=[np.stack([(p[1][k] - m[1][k]) / (2 * step) for p, m in pairs], axis=-1) for k in range(3)],
            amplitude=np.stack([(p[2] - m[2]) / (2 * step) for p, m in pairs], axis=-1)))
    coarse, fine = derivatives
    gradient = fine['d3']
    pair.require(np.allclose(coarse['d3'], gradient, atol=1e-7, rtol=RELATIVE_TOL)
                 and np.allclose(coarse['amplitude'], fine['amplitude'], atol=1e-9, rtol=RELATIVE_TOL), 'Two step derivative agreement')
    inequalities = inequality_rows(excess, gradient, np)
    optimum = margin_search(inequalities, np)
    direction = optimum[:2]
    derivative = gradient @ direction
    # The elbow has no positive excess at the abrupt point. Require an
    # independently resolved strict derivative on its two zero endpoints.
    elbow_zero = derivative[1, excess[1] == 0]
    robust = bool(optimum[2] >= 1e-4 and np.all(elbow_zero < -1e-7))
    direction_sums = [float(d[l > 0].sum() + np.maximum(d[l == 0], 0).sum()) for l, d in zip(excess, derivative)]
    direction_peaks = [float(d[l == l.max()].max()) if l.max() > 0 else float(max(0, d[l == 0].max()))
                       for l, d in zip(excess, derivative)]
    return dict(metrics=['angular_LArm_group', 'world_elbow', 'world_wrist'], endpoints=list(range(33, 38)),
        abrupt_exit_excess=excess.tolist(), angular_world_d3_gradient=gradient.tolist(),
        step_disagreement=float(np.abs(coarse['d3'] - gradient).max()), normalized_max_margin=float(optimum[2]),
        direction=direction.tolist(), direction_endpoint_derivatives=derivative.tolist(),
        direction_positive_sum_derivatives=direction_sums, direction_positive_peak_derivatives=direction_peaks,
        wrist_amplitude_at_abrupt_cm=abrupt_amp.tolist(), wrist_amplitude_gradient_cm=fine['amplitude'].tolist(),
        world_energy_gradients={f'D{n}': fine['world'][n-1][33-n:35, :2].tolist() for n in (1, 2, 3)},
        extension_bound_rad=float(np.linalg.norm(terminal)), hypothesis_supported=robust)


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v885 state')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, sample_count=1, probes=8, coefficients_frames=[33, 34],
        origin='v882 abrupt', tangent='v884 transported terminal tangent', steps=STEPS, direction_box=[-1, 1],
        hypothesis='Angular and wrist exit positive sum and peak all decrease to first order, with max normalized strict margin >=1e-4 and elbow zero endpoints decreasing by >1e-7.',
        costs=['full exit D3 support and sum/peak', 'world D1/D2 exit energy gradients', 'both wrist amplitude gradients',
               'LArm rotation bound and unchanged face', 'GT and perceptual endpoints unavailable'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, model_calls=0, training_steps=0, labels=0, transfer_bytes=0,
        stop='Binding, invariance, anchor, derivative agreement or time failure. Retain STOP, no automatic retry.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        for key in ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop'):
            pair.read_bound(state[key])
        states = {885: state}
        for version in range(884, 832, -1):
            states[version] = med.bound_json(states[version + 1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt and np.array_equal(factual[:, 141:], baseline[:, 141:]), 'Bound capture and expression')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT / row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(baseline, factual, med.bound_json(states[881]['result']), med.bound_json(states[884]['result']),
                         med.bound_json(state['result']), skeleton, mean, std, metric, deps)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostic')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_POSITION_ANGULAR_SENSITIVITY', **result,
            seconds=round(time.monotonic() - started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
