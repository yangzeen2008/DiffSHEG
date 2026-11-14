"""Test one baseline-matching partial axial dose on the open 03000 proxy."""
import os
import time

from assets import c010_e9_larm_proxy_orthogonal_factorial as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '10303a9835859c4d5efc0b9a0e964559dbb8206d6b2f1edba42ac7fd7dbf1df6'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_partial_axis_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_PARTIAL_AXIS_FEASIBILITY'
BISECTION_STEPS = 20
TOL_CM = 1e-6
LIMIT_SECONDS = 60
INHERITED = prior.prior.prior.finite.INHERITED


def analyze(reference, factual, axis, v889, v891, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    joint_id = names.index('LArm')
    dims = slice(3*joint_id, 3*joint_id+3)
    entry = slice(30, 33)
    scale = np.maximum(std, .01)
    delta = prior.relative_logs(reference, factual, mean, std, deps)
    axial = (delta @ axis)[:, None]*axis
    residual = delta-axial
    base_rot = rotation.from_rotvec(reference[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in v891['nodes']]
    i, j = np.triu_indices(10, 1)

    def edit(fraction):
        motion = factual.copy()
        value = base_rot * rotation.from_rotvec(residual + fraction*axial)
        motion[entry, dims] = (value.as_rotvec()-mean[dims])/scale[dims]
        return motion

    def fk(motion):
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(len(motion), 47, 3)
        return deps['fk'](aa, skeleton)[2][:, nodes]

    def wrist_rms(positions):
        wrists = positions[30:40, 1:]
        return 100*np.sqrt(np.square(wrists[i]-wrists[j]).sum(-1).mean(0))

    target = v891['rows']['reference']['wrist_rms_cm'][0]

    def left_rms(motion):
        wrists = fk(motion[30:40])[:, 1]
        return float(100*np.sqrt(np.square(wrists[i]-wrists[j]).sum(-1).mean()))

    pair.require(abs(left_rms(reference)-target) < 2e-9, 'Complete baseline amplitude anchor')
    bracket = [0., 1.]
    endpoint_rms = [left_rms(edit(0.)), left_rms(edit(1.))]
    pair.require(endpoint_rms[0] > target > endpoint_rms[1]
                 and np.allclose(endpoint_rms, [v889['wrist_rms_cm'][2][0], v889['wrist_rms_cm'][1][0]], rtol=0, atol=2e-9),
                 'Bound v889 sign bracket')
    trace = []
    for _ in range(BISECTION_STEPS):
        middle = sum(bracket)/2
        trial_rms = left_rms(edit(middle))
        trace.append([middle, trial_rms])
        bracket[int(trial_rms < target)] = middle
    dose, _ = min(trace, key=lambda row: abs(row[1]-target))
    candidate = edit(dose)
    changed_frames, changed_dims = np.nonzero(candidate != factual)
    pair.require(candidate.dtype == np.float32 and set(changed_frames.tolist()) == {30, 31, 32}
                 and np.all((changed_dims >= dims.start) & (changed_dims < dims.stop)), 'Finite edit support and exact face')
    motions = dict(reference=reference, factual=factual, removed=edit(0.), partial=candidate)
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    profiles, local, world = {}, {}, {}
    factual_xyz = fk(factual)
    base_pose = rotation.from_rotvec(reference[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    fact_pose = rotation.from_rotvec(factual[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    for key, motion in motions.items():
        xyz = factual_xyz if key == 'factual' else fk(motion)
        if key in ('removed', 'partial'):
            pair.require(np.array_equal(xyz[:, 2], factual_xyz[:, 2]) and np.array_equal(xyz[33:], factual_xyz[33:]), 'Right wrist and unedited suffix')
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        local[key] = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        world[key] = [np.diff(xyz, n=n, axis=0)/metric.DT**n for n in (1, 2, 3)]
        pose = rotation.from_rotvec(motion[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
        profiles[key] = dict(wrist_rms_cm=wrist_rms(xyz).tolist(), left_seam_d3=float(local[key][:3].mean()),
            max_left_seam_angle_rad=float(torch.linalg.vector_norm(angular[0][0, 2, arms], dim=-1).max()*metric.DT),
            larm_rad_from_factual=(fact_pose.inv()*pose).magnitude().tolist(),
            larm_rad_from_reference=(base_pose.inv()*pose).magnitude().tolist())
    pair.require(np.allclose(local['removed'], v891['rows']['both']['local_d3_endpoints_30_to_59'], rtol=1e-12, atol=1e-8),
                 'v891 D3 readback')
    costs = {}
    for origin in ('factual', 'reference'):
        costs[origin] = {}
        for key in ('removed', 'partial'):
            diff_local = local[key]-local[origin]
            row = dict(local_d3_delta=diff_local.tolist(), local_exit_positive_sum=float(np.maximum(diff_local[3:6], 0).sum()))
            for n, (actual, control) in enumerate(zip(world[key], world[origin]), start=1):
                change = actual-control
                if origin == 'factual':
                    pair.require(not np.any(change[:30-n]) and not np.any(change[33:]), 'Exact derivative support')
                energy = (2*control*change+change**2).sum(-1)
                exit_energy = np.maximum(energy[33-n:36-n], 0)
                row[f'D{n}'] = dict(first_endpoint=n, energy_delta=energy.tolist(), vector_delta=change.tolist(),
                    exit_positive_sums=exit_energy.sum(0).tolist(), exit_positive_peaks=exit_energy.max(0).tolist())
            costs[origin][key] = row
    old, new = costs['factual']['removed'], costs['factual']['partial']
    fact_seam = profiles['factual']['left_seam_d3']
    seam_retained = (fact_seam-profiles['partial']['left_seam_d3'])/(fact_seam-profiles['removed']['left_seam_d3'])
    checks = dict(amplitude_match=bool(abs(profiles['partial']['wrist_rms_cm'][0]-target) <= TOL_CM),
                  seam_gain_retained=bool(seam_retained >= .25),
                  local_exit_no_larger=bool(new['local_exit_positive_sum'] <= old['local_exit_positive_sum']),
                  world_exit_no_larger=all(x <= y for x, y in zip(new['D3']['exit_positive_sums'][:2], old['D3']['exit_positive_sums'][:2])))
    return dict(fraction_retained=dose, endpoint_rms_cm=endpoint_rms, amplitude_probes=trace, final_bracket=bracket,
                reference_amplitude_cm=target, seam_gain_retained=float(seam_retained), profiles=profiles,
                costs=costs, checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v891')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=oracle.transfer.CASE, samples=1, edit_frames=[30, 31, 32],
        controls=['complete baseline history', 'complete own history', 'full axial removal'],
        dose_rule='Bisect [0,1] exactly 20 times on FP32 left wrist RMS, choose closest tested midpoint, then evaluate one dose.',
        target='Unlabeled complete baseline history RMS', amplitude_tol_cm=TOL_CM, amplitude_probes_max=23, tail_frames=0,
        hypothesis='Match reference RMS, retain >=25% of full-removal cross-seam local D3 reduction versus factual, and no larger local, elbow or wrist D3 exit positive sums than full removal.',
        costs=['full D1/D2/D3 world trajectories and energy deltas', 'left local D3, seam angle and pose rotation', 'bilateral wrist RMS and exact face'],
        cpu_threads=1, limit_seconds=LIMIT_SECONDS, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, bracketing, invariance, parity or time failure. Preserve STOP, no automatic retry.'))
    try:
        for key in INHERITED:
            pair.read_bound(state[key])
        states = {891: state}
        for version in range(890, 834, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        base, own, _ = oracle.load_pair(pair.admission(), oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                       med.current_run.OUT, states[838]['generation'], np)
        reference = np.concatenate((own[:30], base[30:]), axis=0)
        saved = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        pair.require(np.array_equal(reference, saved), 'Exact v839 oracle')
        audit = med.bound_json(states[845]['partial_target_free'])
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(oracle.transfer.SOURCE), deps['names'], np)
        v889 = med.bound_json(states[889]['result'])
        result = analyze(reference, own, np.asarray(v889['axis']), v889, med.bound_json(state['result']), skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-started <= LIMIT_SECONDS and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_PROXY_PARTIAL_AXIS_FEASIBILITY', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
