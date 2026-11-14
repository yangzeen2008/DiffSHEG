"""Localize the v882 axis-removal exit cost on the already open capture."""
import itertools
import os
import time

from assets import c010_e9_real_warm_larm_direction_removal as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'e71372d7901b4246286db660a2945fa7bb2fdcf4838842b2e9a42824f5d1d548'
CURRENT_SHA = '717e6800f19ff92e7448f2a6c03eb217473a55d946b3be2eafcf7cebce14fcd4'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_support_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_CORRECTION_SUPPORT'
FRAMES = (30, 31, 32)
LIMIT_SECONDS = 60


def analyze(baseline, right, axis_record, skeleton, mean, std, metric, deps, anchor):
    np, torch, names, Rotation = (deps[key] for key in ('np', 'torch', 'names', 'Rotation'))
    joint_id = names.index('LArm')
    dims = slice(3 * joint_id, 3 * joint_id + 3)
    arms = list(deps['groups'](names)[0]['left_arm'])
    arm_position = arms.index(joint_id)
    scale = np.maximum(std, .01)
    axis = np.asarray(axis_record['axis'])
    delta = prior.prior.relative_logs(baseline, right, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis_record['local_relative_logs'][0])), 'Frozen relative logs')
    rotations = Rotation.from_rotvec(baseline[30:33, dims].astype(np.float64) * scale[dims] + mean[dims])
    residual = delta - (delta @ axis)[:, None] * axis
    corrected = ((rotations * Rotation.from_rotvec(residual)).as_rotvec() - mean[dims]) / scale[dims]
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in ('LHand', 'RHand')]
    i, j = np.triu_indices(10, 1)

    def readout(mask):
        motion = right.copy()
        frames = [frame for bit, frame in enumerate(FRAMES) if mask & (1 << bit)]
        motion[frames, dims] = corrected[[frame - 30 for frame in frames]]
        changed_frames, changed_channels = np.nonzero(motion != right)
        pair.require(set(changed_frames.tolist()) == set(frames)
                     and all(dims.start <= index < dims.stop for index in changed_channels), 'Isolated frame edit')
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:40].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        velocity, _, jerk = (value[0, :, arms].numpy() for value in angular)
        d3 = np.square(jerk).sum(-1).mean(-1)
        aa = (motion[30:40, :141].astype(np.float64) * scale + mean).reshape(10, 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes] * 100
        wrist = np.sqrt(np.square(xyz[i] - xyz[j]).sum(-1).mean(0))
        return velocity, jerk, d3, xyz, dict(frames=frames, left_wrist_rms_cm=float(wrist[0]),
            right_wrist_rms_cm=float(wrist[1]), cross_seam_d3=float(d3[:3].mean()), exit_d3=d3[3:6].tolist())

    reads = [readout(mask) for mask in range(8)]
    vel0, jerk0, d30, xyz0, _ = reads[0]
    rows, exits = [], []
    for mask, (velocity, jerk, d3, xyz, row) in enumerate(reads):
        dv, dj = velocity - vel0, jerk - jerk0
        expected_velocity = {end for frame in row['frames'] for end in (frame, frame + 1)}
        actual_velocity = set((np.flatnonzero(np.any(dv != 0, axis=(1, 2))) + 28).tolist())
        pair.require(actual_velocity == expected_velocity and np.array_equal(xyz[:, 1], xyz0[:, 1]), 'Velocity support and right wrist invariance')
        pair.require(np.allclose(np.diff(dv, n=2, axis=0) / metric.DT**2, dj, rtol=1e-9, atol=1e-10), 'Jerk vector reconstruction')
        mixed = 2 * (jerk0 * dj).sum(-1).mean(-1)
        squared = np.square(dj).sum(-1).mean(-1)
        pair.require(np.allclose(mixed + squared, d3 - d30, rtol=1e-9, atol=1e-8), 'Energy reconstruction')
        exit_delta = (d3 - d30)[3:6]
        exits.append(exit_delta)
        rows.append(dict(mask=mask, **row, exit_d3_delta=exit_delta.tolist(),
                         exit_interaction=mixed[3:6].tolist(), exit_delta_squared=squared[3:6].tolist(),
                         larm_velocity_delta_endpoints_30_to_33=dv[2:6, arm_position].tolist(),
                         larm_jerk_delta_endpoints_33_to_35=dj[3:6, arm_position].tolist()))
    for mask, name in ((0, 'right_history'), (7, 'remove_axis')):
        reference = anchor['rows'][name]
        for key in ('left_wrist_rms_cm', 'right_wrist_rms_cm'):
            pair.require(abs(rows[mask][key] - reference[key]) < 2e-9, 'v882 wrist anchor')
        pair.require(np.allclose(rows[mask]['exit_d3'], reference['left_exit_d3'], rtol=1e-12, atol=1e-8), 'v882 exit anchor')
    marginal = np.zeros((3, 3))
    for order in itertools.permutations(range(3)):
        mask = 0
        for bit in order:
            expanded = mask | (1 << bit)
            marginal[bit] += (exits[expanded] - exits[mask]) / 6
            mask = expanded
    pair.require(np.allclose(marginal.sum(axis=0), exits[7], rtol=1e-12, atol=1e-9), 'Frame attribution closes')
    fractions = exits[4][1:] / exits[7][1:]
    return dict(rows=rows, frame_marginal_exit_d3=marginal.tolist(), frame_32_fraction_e34_e35=fractions.tolist(),
                hypothesis_supported=bool(np.all(fractions >= .75)))


def main():
    started = time.monotonic()
    for key, value in dict(CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1').items():
        os.environ[key] = value
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(CURRENT) == CURRENT_SHA, 'Current v882 and local-route readback')
    state = joint.read(SOURCE)
    pair.require(state['next_single_unit'] == UNIT and not owner.REAL.exists()
                 and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=CURRENT_SHA,
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, joint='LArm', frames=FRAMES,
        controls='Eight subsets, fixed factual right-history capture, no change outside selected LArm frames',
        hypothesis='Frame 32 alone reproduces at least 75 percent of the positive exit D3 changes at both 34 and 35.',
        costs=['D3 vectors and energy at exit 33–35', 'cross-seam D3', 'both wrist RMS', 'edited pose support',
               'other joints and face bitwise fixed', 'target-based and perceptual quality not evaluated'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, model_calls=0, training_steps=0, labels=0, transfer_bytes=0,
        stop='Binding, invariance, anchor, reconstruction or wall time failure. Preserve STOP and no automatic retry.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        for key in ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop'):
            pair.read_bound(state[key])
        states = {882: state}
        for version in range(881, 832, -1):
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
        result = analyze(baseline, right, axis_record, skeleton, mean, std, metric, deps, anchor)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostic')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_CORRECTION_SUPPORT', **result,
            seconds=round(time.monotonic() - started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
