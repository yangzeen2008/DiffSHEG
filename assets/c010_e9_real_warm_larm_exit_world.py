"""Measure the fixed v884 edit in the established FK position coordinates."""
import os
import time

from assets import c010_e9_real_warm_larm_exit_extension as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'ac3e8121f90d716f15484c0ee728fb60b1a75416ce25f5ec2269527410188adb'
OUT = ROOT / 'logs/c010_fm_e9_real_warm_larm_exit_world_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_REAL_WARM_LARM_EXIT_EXTENSION_WORLD_COST'
NAMES = ('LShoulder', 'LArm', 'LArm1', 'LHand', 'RShoulder', 'RArm', 'RArm1', 'RHand')
LIMIT_SECONDS = 60


def analyze(baseline, factual, axis_record, anchor, skeleton, mean, std, metric, deps):
    np, names, rotation = (deps[key] for key in ('np', 'names', 'Rotation'))
    larm = names.index('LArm')
    dims = slice(3 * larm, 3 * larm + 3)
    scale = np.maximum(std, .01)
    axis = np.asarray(axis_record['axis'])
    delta = prior.prior.prior.prior.relative_logs(baseline, factual, mean, std, deps)
    pair.require(np.array_equal(delta, np.asarray(axis_record['local_relative_logs'][0])), 'Frozen relative logs')

    def rotations(motion, frames):
        return rotation.from_rotvec(motion[frames, dims].astype(np.float64) * scale[dims] + mean[dims])

    def write(motion, frames, values):
        motion[frames, dims] = (values.as_rotvec() - mean[dims]) / scale[dims]

    abrupt = factual.copy()
    entry = slice(30, 33)
    write(abrupt, entry, rotations(baseline, entry) * rotation.from_rotvec(delta - (delta @ axis)[:, None] * axis))
    terminal = (rotations(factual, 32).inv() * rotations(abrupt, 32)).as_rotvec()
    pair.require(np.array_equal(terminal, np.asarray(anchor['terminal_tangent_rad'])), 'v884 terminal tangent')
    extended = abrupt.copy()
    tail = slice(33, 35)
    write(extended, tail, rotations(factual, tail) * rotation.from_rotvec(np.asarray(prior.WEIGHTS)[:, None] * terminal))
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in NAMES]
    i, j = np.triu_indices(10, 1)
    xyz = {}
    amplitudes = {}
    for key, motion in dict(factual=factual, abrupt=abrupt, extended=extended).items():
        aa = (motion[:, :141].astype(np.float64) * scale + mean).reshape(len(motion), 47, 3)
        xyz[key] = deps['fk'](aa, skeleton)[2][:, nodes]
        wrist = xyz[key][30:40, [3, 7]]
        amplitude = 100 * np.sqrt(np.square(wrist[i] - wrist[j]).sum(-1).mean(0))
        ref = anchor['rows'][key]
        pair.require(np.allclose(amplitude, [ref['left_wrist_rms_cm'], ref['right_wrist_rms_cm']], rtol=0, atol=2e-9), 'v884 wrist anchor')
        amplitudes[key] = amplitude.tolist()
    stable_nodes = [0, 1, 4, 5, 6, 7]
    for key, last in (('abrupt', 32), ('extended', 34)):
        pair.require(np.array_equal(xyz[key][:, stable_nodes], xyz['factual'][:, stable_nodes])
                     and np.array_equal(xyz[key][:30], xyz['factual'][:30])
                     and np.array_equal(xyz[key][last+1:], xyz['factual'][last+1:]), 'Frozen positions outside edit')

    rows = {}
    for order in (1, 2, 3):
        end = 34 + order
        support = slice(30 - order, end + 1 - order)
        exit_support = slice(3, None)
        vectors = {key: np.diff(points, n=order, axis=0) / metric.DT**order for key, points in xyz.items()}
        reference = vectors['factual'][support]
        record = dict(endpoints=list(range(30, end+1)), factual_vectors=reference.tolist())
        for key, last in (('abrupt', 32), ('extended', 34)):
            actual = vectors[key]
            original = vectors['factual']
            pair.require(np.array_equal(actual[:30-order], original[:30-order])
                         and np.array_equal(actual[last+1:], original[last+1:]), 'Full derivative support')
            delta_v = actual[support] - reference
            delta_energy = np.square(actual[support]).sum(-1) - np.square(reference).sum(-1)
            pair.require(np.allclose(delta_energy, (2 * reference * delta_v + delta_v**2).sum(-1), atol=1e-12, rtol=1e-9), 'Energy identity')
            positive = np.maximum(delta_energy[exit_support], 0)
            record[key] = dict(vector_delta=delta_v.tolist(), energy_delta=delta_energy.tolist(),
                exit_positive_sum=positive.sum(axis=0).tolist(), exit_positive_peak=positive.max(axis=0).tolist(),
                full_positive_peak=np.maximum(delta_energy, 0).max(axis=0).tolist(),
                full_delta_vector_peak=np.linalg.norm(delta_v, axis=-1).max(axis=0).tolist())
        rows[f'D{order}'] = record
    d3 = rows['D3']
    checks = {f'{name}_{metric_key}': d3['extended'][metric_key][index] <= d3['abrupt'][metric_key][index]
              for index, name in ((2, 'elbow'), (3, 'wrist'))
              for metric_key in ('exit_positive_sum', 'exit_positive_peak')}
    return dict(joints=NAMES, wrist_rms_cm=amplitudes, rows=rows, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v884 state')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT / 'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=pair.CASE, sample_count=1, controls=['factual', 'v882 abrupt', 'v884 linear'],
        joints=NAMES, support='Frame 30 through 34+order, exit from 33, verify all outside',
        hypothesis='Both left elbow and wrist exit D3 positive energy excess sum and peak do not rise versus abrupt.',
        costs=['world D1/D2/D3 vectors and energies', 'exit sums and peaks', 'full support peaks', 'both wrist RMS',
               'existing v884 pose and face costs', 'GT and perceptual endpoints unavailable'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, model_calls=0, training_steps=0, labels=0, transfer_bytes=0,
        stop='Binding, invariance, anchor or time failure. Retain STOP, no automatic retry.'))
    try:
        from utils import c010_arm_screen_metrics as metric

        for key in ('prior_stop', 'deferred_complement', 'serialization_stop', 'first_attempt_stop', 'numerical_stop'):
            pair.read_bound(state[key])
        states = {884: state}
        for version in range(883, 832, -1):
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
        result = analyze(baseline, factual, med.bound_json(states[881]['result']), med.bound_json(state['result']),
                         skeleton, mean, std, metric, deps)
        pair.require(time.monotonic() - started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU diagnostic')
        pair.save(OUT / 'result.json', dict(status='COMPLETE_REAL_WARM_LARM_EXIT_EXTENSION_WORLD_COST', **result,
            seconds=round(time.monotonic() - started, 3), quality_rows=0, label_reads=0, full_model_calls=0,
            training_steps=0, transfer_bytes=0, naturalness='UNKNOWN', coordination='UNKNOWN', contact='UNKNOWN'))
    except Exception as exc:
        pair.save(OUT / 'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic() - started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
