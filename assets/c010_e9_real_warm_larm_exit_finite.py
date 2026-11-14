"""Check one frozen finite step along the v886 direction in capture precision."""
import os
import time

from assets import c010_e9_real_warm_larm_exit_sensitivity as prior
from assets.c010_e9_real_warm_larm_direction import relative_logs


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '9a129d936ccfcef7d17d4354227e43253d2da9513d0617e79e5ab09cf0f4dd1a'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_finite_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_FINITE_MARGIN_CHECK'
DOSE = .25
LIMIT = 60
INHERITED = ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop')


def analyze(baseline, factual, axis_record, angular_anchor, sensitivity, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    arm = names.index('LArm')
    dims = slice(3 * arm, 3 * arm + 3)
    scale = np.maximum(std, .01)
    axis = np.asarray(axis_record['axis'])
    delta = relative_logs(baseline, factual, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis_record['local_relative_logs'][0])), 'Bound v881 rotations')

    def rotations(motion, frames):
        return rotation.from_rotvec(motion[frames, dims].astype(np.float64) * scale[dims] + mean[dims])

    abrupt = factual.copy()
    entry = slice(30, 33)
    removed = rotations(baseline, entry) * rotation.from_rotvec(delta - (delta @ axis)[:, None] * axis)
    abrupt[entry, dims] = (removed.as_rotvec() - mean[dims]) / scale[dims]
    tangent = (rotations(factual, 32).inv() * rotations(abrupt, 32)).as_rotvec()
    pair.require(np.array_equal(tangent, np.asarray(angular_anchor['terminal_tangent_rad'])), 'Bound v884 tangent')
    tail = slice(33, 35)
    weights = DOSE * np.asarray(sensitivity['direction'])
    candidate = abrupt.copy()
    edited = rotations(factual, tail) * rotation.from_rotvec(weights[:, None] * tangent)
    candidate[tail, dims] = (edited.as_rotvec() - mean[dims]) / scale[dims]
    frames, channels = np.nonzero(candidate != abrupt)
    pair.require(candidate.dtype == np.float32 and set(frames.tolist()) == {33, 34}
                 and all(dims.start <= ch < dims.stop for ch in channels), 'Two-frame float32 intervention')

    nodes = [skeleton['joint_nodes'][names.index(n)] for n in prior.prior.NAMES]
    left = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)

    def measure(motion):
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        local = angular[2][0, :, left].square().sum(-1).mean(-1).numpy()
        aa = (motion[:, :141].astype(np.float64) * scale + mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        world = {n: np.diff(xyz, n=n, axis=0) / metric.DT**n for n in (1, 2, 3)}
        wrist = xyz[30:40, [3, 7]]
        amplitude = 100 * np.sqrt(np.square(wrist[i] - wrist[j]).sum(-1).mean(0))
        return local, world, xyz, amplitude

    reference, original, updated = [measure(motion) for motion in (factual, abrupt, candidate)]
    pair.require(np.array_equal(updated[2][:, [0, 1, 4, 5, 6, 7]], reference[2][:, [0, 1, 4, 5, 6, 7]])
                 and np.array_equal(updated[0][:3], original[0][:3])
                 and np.array_equal(updated[0][8:], reference[0][8:]), 'Spatial invariants and local D3 support')
    local = np.stack([row[0] - reference[0] for row in (original, updated)])[:, :8]
    world = {}
    for n in (1, 2, 3):
        ref = reference[1][n]
        vectors = np.stack([row[1][n] - ref for row in (original, updated)])
        start, end = 30 - n, 35
        pair.require(not np.any(vectors[:, :start]) and not np.any(vectors[:, end:]), 'Exact derivative support')
        change = vectors[:, start:end]
        energy = (2 * ref[start:end] * change + change**2).sum(-1)
        world[f'D{n}'] = dict(endpoints=list(range(30, 35+n)), vector_deltas=change.tolist(), energy_deltas=energy.tolist(),
            exit_positive_sums=np.maximum(energy[:, 3:], 0).sum(axis=1).tolist(),
            full_positive_peaks=np.maximum(energy, 0).max(axis=1).tolist())
    # Order the three quantities exactly as in the v886 directional analysis.
    excess = np.concatenate((local[:, None, 3:8], np.asarray(world['D3']['energy_deltas'])[:, 3:, 2:4].transpose(0, 2, 1)), axis=1)
    pair.require(np.allclose(excess[0], sensitivity['abrupt_exit_excess'], rtol=1e-12, atol=1e-8), 'Bound v886 exit origin')
    positive = np.maximum(excess, 0)
    sums, peaks = positive.sum(axis=2), positive.max(axis=2)
    amplitudes = np.stack([row[3] for row in (reference, original, updated)])
    retention = (amplitudes[2, 0] - amplitudes[0, 0]) / (amplitudes[1, 0] - amplitudes[0, 0])
    checks = dict(angular_and_wrist_sum_and_peak_drop=bool(np.all(sums[1, [0, 2]] < sums[0, [0, 2]])
        and np.all(peaks[1, [0, 2]] < peaks[0, [0, 2]])), elbow_no_positive_excess=bool(sums[1, 1] == 0),
        wrist_gain_retained=bool(retention >= .95), right_wrist_unchanged=bool(np.all(amplitudes[:, 1] == amplitudes[0, 1])))
    return dict(checks=checks, hypothesis_supported=all(checks.values()), coefficients=weights.tolist(),
        d3_exit_excess=excess.tolist(), d3_positive_sums=sums.tolist(), d3_positive_peaks=peaks.tolist(),
        local_d3_full_support=local.tolist(), world=world, wrist_amplitudes_cm=amplitudes.tolist(), retention=float(retention),
        pose_edits_rad=(rotations(factual, tail).inv() * rotations(candidate, tail)).magnitude().tolist(),
        linear_prediction_error=(excess[1] - excess[0] - DOSE * np.asarray(sensitivity['direction_endpoint_derivatives'])).tolist())


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v886')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    sensitivity = med.bound_json(state['result'])
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, samples=1, candidate_evaluations=1,
        controls=['factual right history', 'v882 abrupt'], frames=[33, 34], direction=sensitivity['direction'], dose=DOSE,
        dose_basis='One quarter is below half of the smallest first-order headroom ratio among newly increasing D3 endpoints.',
        hypothesis='Angular and wrist D3 exit positive sums and peaks strictly decrease, elbow stays zero, and left wrist retains at least 95 percent of the recovery.',
        costs=['world D1/D2/D3 full support vectors and energy', 'local D3', 'added pose rotation', 'bilateral wrist amplitude',
               'face and non-LArm local channels bitwise fixed', 'GT, naturalness and coordination unknown'],
        cpu_threads=1, wall_limit_seconds=LIMIT, model_calls=0, labels=0, training_steps=0, transfer_bytes=0,
        stop='Binding, invariance, numerical anchor or time failure. Preserve STOP and no automatic retry.'))
    try:
        for key in INHERITED:
            pair.read_bound(state[key])
        states = {886: state}
        for version in range(885, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        levels = np.asarray(sensitivity['abrupt_exit_excess'])
        slopes = np.asarray(sensitivity['direction_endpoint_derivatives'])
        rising = (levels < 0) & (slopes > 0)
        limit = float(np.min(-levels[rising] / slopes[rising]))
        pair.require(DOSE < limit / 2, 'Frozen dose below half first-order headroom')
        info = pair.admission()
        _, _, factual, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt and np.array_equal(factual[:, 141:], baseline[:, 141:]), 'Bound captures')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT / row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(baseline, factual, med.bound_json(states[881]['result']), med.bound_json(states[884]['result']),
                         sensitivity, skeleton, mean, std, metric, deps)
        pair.require(time.monotonic() - started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_FINITE_MARGIN_CHECK', **result,
            seconds=round(time.monotonic() - started, 3), first_order_headroom_limit=limit, quality_rows=0, label_reads=0,
            full_model_calls=0, training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
