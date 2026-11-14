"""Test a two-frame linear continuation of the isolated LArm correction."""
import os
import time

from assets import c010_e9_real_warm_larm_exit_support as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '970b114d89257906c8bd26fb78b3bd6ebae93cc3856ccc8c154a237044d5db87'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_extension_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_EXTENSION_FEASIBILITY'
LIMIT_SECONDS = 60
WEIGHTS = (2 / 3, 1 / 3)


def analyze(baseline, right, axis_record, anchor, skeleton, mean, std, metric, deps):
    np, torch, names, Rotation = (deps[key] for key in ('np', 'torch', 'names', 'Rotation'))
    index = names.index('LArm')
    dims = slice(3 * index, 3 * index + 3)
    scale = np.maximum(std, .01)
    axis = np.asarray(axis_record['axis'])
    delta = prior.prior.prior.relative_logs(baseline, right, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis_record['local_relative_logs'][0])), 'Frozen relative logs')

    def rotations(motion, frames):
        return Rotation.from_rotvec(motion[frames, dims].astype(np.float64) * scale[dims] + mean[dims])

    def write(motion, frames, rotation):
        motion[frames, dims] = (rotation.as_rotvec() - mean[dims]) / scale[dims]

    abrupt = right.copy()
    write(abrupt, slice(30, 33), rotations(baseline, slice(30, 33))
          * Rotation.from_rotvec(delta - (delta @ axis)[:, None] * axis))
    # In R_base Exp(delta) Exp(c) coordinates, the exact final correction
    # is a transported tangent. Reuse this direction on the next two factual rotations.
    frames = slice(33, 35)
    terminal = (rotations(right, 32).inv() * rotations(abrupt, 32)).as_rotvec()
    extended = abrupt.copy()
    write(extended, frames, rotations(right, frames) * Rotation.from_rotvec(np.asarray(WEIGHTS)[:, None] * terminal))
    changed_frames, changed_dims = np.nonzero(extended != abrupt)
    pair.require(set(changed_frames.tolist()) == {33, 34} and all(dims.start <= value < dims.stop for value in changed_dims),
                 'Only new LArm frames 33 and 34')

    left = list(deps['groups'](names)[0]['left_arm'])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]
    i, j = np.triu_indices(10, 1)
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))

    def readout(motion):
        # Evaluate the entire subsequent trajectory, including later seams.
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        d3 = angular[2][0, :, left].square().sum(-1).mean(-1).numpy()
        aa = (motion[30:40, :141].astype(np.float64) * scale + mean).reshape(10, 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes] * 100
        wrist = np.sqrt(np.square(xyz[i] - xyz[j]).sum(-1).mean(0))
        angle = (rotations(right, slice(30, 35)).inv() * rotations(motion, slice(30, 35))).magnitude()
        return d3, xyz, dict(left_wrist_rms_cm=float(wrist[0]), right_wrist_rms_cm=float(wrist[1]),
            cross_seam_d3=float(d3[:3].mean()), larm_pose_change_rad=angle.tolist())

    base_d3, base_xyz, base_row = readout(right)
    abrupt_d3, abrupt_xyz, abrupt_row = readout(abrupt)
    extension_d3, extension_xyz, extension_row = readout(extended)
    for row, d3, index in ((base_row, base_d3, 0), (abrupt_row, abrupt_d3, 7)):
        ref = anchor['rows'][index]
        pair.require(abs(row['left_wrist_rms_cm'] - ref['left_wrist_rms_cm']) < 2e-9
                     and np.allclose(d3[3:6], ref['exit_d3'], rtol=1e-12, atol=1e-8), 'v883 reference readback')
    pair.require(np.array_equal(base_xyz[:, 1], abrupt_xyz[:, 1]) and np.array_equal(base_xyz[:, 1], extension_xyz[:, 1])
                 and np.array_equal(abrupt_d3[:3], extension_d3[:3]) and np.array_equal(base_d3[8:], extension_d3[8:]),
                 'Right wrist, cross seam and endpoints from 38 held')
    old_exit = (abrupt_d3 - base_d3)[3:8]
    new_exit = (extension_d3 - base_d3)[3:8]
    old_positive, new_positive = np.maximum(old_exit, 0), np.maximum(new_exit, 0)
    gained = abrupt_row['left_wrist_rms_cm'] - base_row['left_wrist_rms_cm']
    retention = (extension_row['left_wrist_rms_cm'] - base_row['left_wrist_rms_cm']) / gained
    checks = dict(both_original_increases_reduced=bool(np.all(new_exit[1:3] < old_exit[1:3])),
        positive_excess_sum_no_larger=bool(new_positive.sum() <= old_positive.sum()),
        positive_excess_peak_no_larger=bool(new_positive.max() <= old_positive.max()),
        retained_left_wrist_gain_at_least_75_percent=bool(retention >= .75))
    return dict(rows=dict(factual=base_row, abrupt=abrupt_row, extended=extension_row), checks=checks,
        hypothesis_supported=all(checks.values()), wrist_gain_retention=retention, exit_endpoints=list(range(33, 38)),
        abrupt_exit_delta=old_exit.tolist(), extended_exit_delta=new_exit.tolist(), terminal_tangent_rad=terminal.tolist(),
        positive_excess_sum=[float(old_positive.sum()), float(new_positive.sum())],
        positive_excess_peak=[float(old_positive.max()), float(new_positive.max())],
        added_left_wrist_peak_displacement_cm=float(np.linalg.norm(extension_xyz[:, 0] - abrupt_xyz[:, 0], axis=-1).max()))


def main():
    started = time.monotonic()
    for key, value in dict(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1').items():
        os.environ[key] = value
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v883 state')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, sample_count=1, controls=['factual', 'v882 abrupt', 'two-frame linear'],
        original_frames=[30, 31, 32], added_frames=[33, 34], weights=WEIGHTS, exit_endpoints=list(range(33, 38)),
        hypothesis='Both e34/e35 excesses strictly fall, positive excess sum and peak across e33:e37 do not increase, and left-wrist RMS recovery retains at least 75 percent.',
        costs=['exit D3 on complete affected support', 'later seams', 'cross-seam D3', 'both wrist RMS', 'LArm rotation and left wrist displacement',
               'other pose and expression channels bitwise held', 'GT and perceptual endpoints unavailable'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, model_calls=0, training_steps=0, labels=0, transfer_bytes=0,
        stop='Binding, invariance, anchor or time failure. Retain STOP, no automatic retry.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        for key in ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop'):
            pair.read_bound(state[key])
        states = {883: state}
        for version in range(882, 832, -1):
            states[version] = med.bound_json(states[version + 1]['source_state'])
        anchor = med.bound_json(state['result'])
        axis_record = med.bound_json(states[881]['result'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        baseline = np.concatenate((own[:30], base[30:]), axis=0)
        audit = med.bound_json(states[845]['partial_target_free'])
        pair.require(audit['capture'] == receipt and np.array_equal(right[:, 141:], baseline[:, 141:]), 'Bound capture and expression')
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT / row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(baseline, right, axis_record, anchor, skeleton, mean, std, metric, deps)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostic')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_EXTENSION_FEASIBILITY', **result,
            seconds=round(time.monotonic() - started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
