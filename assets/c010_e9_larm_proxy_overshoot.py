"""Attribute the v889 amplitude overshoot with an output-coordinate factorial."""
import os
import time

from assets import c010_e9_larm_exit_transfer_admission as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '6e853ac2e8c6a4a3daaa280daf2de0da6aa39e771935fae9648038aec06c7ec7'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_overshoot_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_AXIS_PROXY_AMPLITUDE_OVERSHOOT_ATTRIBUTION'
LIMIT = 60


def analyze(reference, factual, axis, coefficients, anchor, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    index = names.index('LArm')
    dims = slice(3*index, 3*index+3)
    scale = np.maximum(std, .01)
    entry, tail = slice(30, 33), slice(33, 35)

    def rot(motion, frames):
        return rotation.from_rotvec(motion[frames, dims].astype(np.float64)*scale[dims]+mean[dims])

    def edit(motion, frames, new_rotation):
        result = motion.copy()
        result[frames, dims] = (new_rotation.as_rotvec()-mean[dims])/scale[dims]
        frame, channel = np.nonzero(result != motion)
        pair.require(set(frame.tolist()) == set(range(frames.start, frames.stop))
                     and np.all((channel >= dims.start) & (channel < dims.stop)), 'Isolated edits')
        return result

    relative = prior.finite.relative_logs(reference, factual, mean, std, deps)
    axial = (relative @ axis)[:, None]*axis
    base_rotation = rot(reference, entry)
    axis_only = edit(reference, entry, base_rotation*rotation.from_rotvec(axial))
    residual = edit(factual, entry, base_rotation*rotation.from_rotvec(relative-axial))
    tangent = (rot(factual, 32).inv()*rot(residual, 32)).as_rotvec()
    finite = edit(residual, tail, rot(factual, tail)*rotation.from_rotvec(coefficients[:, None]*tangent))
    profiles = dict(reference=reference, axis_only=axis_only, residual=residual, factual=factual, finite=finite)
    nodes = [skeleton['joint_nodes'][names.index(n)] for n in ('LArm1', 'LHand', 'RHand')]
    left_arm = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)
    pair_vectors, positions, rows = {}, {}, {}
    for name, motion in profiles.items():
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]*100
        positions[name] = xyz
        pair_vectors[name] = xyz[i+30, 1]-xyz[j+30, 1]
        wrist = xyz[i+30, 1:]-xyz[j+30, 1:]
        rms = np.sqrt(np.square(wrist).sum(-1).mean(0))
        local, face = deps['physical'](torch.from_numpy(motion[None, 27:40].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](local, face, metric.DT)
        d3 = angular[2][0, :, left_arm].square().sum(-1).mean(-1).tolist()
        world = {f'D{n}': np.square(np.diff(xyz/100, n=n, axis=0)/metric.DT**n).sum(-1)[30-n:35].tolist()
                 for n in (1, 2, 3)}
        rows[name] = dict(wrist_rms_cm=rms.tolist(), local_d3_endpoints_30_to_39=d3, world_energy=world)
    for name, control in (('axis_only', 'reference'), ('residual', 'factual'), ('finite', 'factual')):
        pair.require(np.array_equal(positions[name][:, 2], positions[control][:, 2])
                     and np.array_equal(profiles[name][:, 141:], profiles[control][:, 141:]), 'Right wrist and face invariance')
    for name, expected in zip(('reference', 'factual', 'residual', 'finite'), anchor['wrist_rms_cm']):
        pair.require(np.allclose(rows[name]['wrist_rms_cm'], expected, rtol=0, atol=2e-9), 'v889 wrist anchor')

    base = pair_vectors['reference']
    square = lambda x: np.square(x).sum(-1)
    energy = {name: square(value)-square(base) for name, value in pair_vectors.items()}
    contributions = dict(residual=energy['residual'], axis_only=energy['axis_only'],
        axis_given_residual=energy['factual']-energy['residual'],
        factorial_interaction=energy['factual']-energy['residual']-energy['axis_only'],
        finite_given_residual=energy['finite']-energy['residual'])
    for key, name, origin in (('residual', 'residual', 'reference'), ('axis_only', 'axis_only', 'reference'),
                              ('axis_given_residual', 'factual', 'residual'), ('finite_given_residual', 'finite', 'residual')):
        u = pair_vectors[origin]
        d = pair_vectors[name]-u
        linear = 2*(u*d).sum(-1)
        squared = square(d)
        pair.require(np.allclose(linear+squared, contributions[key], rtol=1e-9, atol=1e-10), 'Per-pair energy identity')
        contributions[f'{key}_cross'] = linear
        contributions[f'{key}_square'] = squared
    partitions = dict(entry_inside=(j < 3), entry_to_rest=(i < 3) & (j >= 3), rest_inside=(i >= 3),
                      touches_tail=((3 <= i) & (i < 5)) | ((3 <= j) & (j < 5)))
    totals = {key: dict(total=float(value.sum()/45), **{name: float(value[mask].sum()/45) for name, mask in partitions.items()})
              for key, value in contributions.items()}
    observed = totals['residual']
    hypothesis = bool(observed['total'] > 0 and observed['entry_to_rest'] > .5*observed['total']
                      and totals['axis_given_residual']['total'] < 0)
    return dict(rows=rows, pair_contributions=totals, frame_pairs=list(zip((i+30).tolist(), (j+30).tolist())),
                pair_values={key: value.tolist() for key, value in contributions.items()}, hypothesis_supported=hypothesis)


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v889')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=oracle.transfer.CASE, support=[30, 40], frame_pairs=45,
        controls=['full baseline history', 'axis only', 'residual only', 'full own history', 'v889 finite tail'],
        hypothesis='Residual overshoot is positive with >50% from pairs between first three and last seven frames; restoring the axis decreases it.',
        costs=['two wrist amplitudes', 'left local D3', 'elbow/wrist world D1/D2/D3', 'pose and face edit invariance'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, physical identity, invariance or time failure. Retain STOP.'))
    try:
        for key in prior.finite.INHERITED:
            pair.read_bound(state[key])
        states = {889: state}
        for version in range(888, 834, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        base, own, _ = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                       med.current_run.OUT, states[838]['generation'], np)
        reference = np.concatenate((own[:30], base[30:]), axis=0)
        saved_oracle = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        pair.require(np.array_equal(reference, saved_oracle), 'Exact v839 oracle')
        audit = med.bound_json(states[845]['partial_target_free'])
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(oracle.transfer.SOURCE), deps['names'], np)
        anchor = med.bound_json(state['result'])
        result = analyze(reference, own, np.asarray(anchor['axis']), np.asarray(anchor['coefficients']), anchor, skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-start <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_AXIS_PROXY_AMPLITUDE_OVERSHOOT_ATTRIBUTION', **result,
            seconds=round(time.monotonic()-start, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
