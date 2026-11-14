"""Test the equal-wrist-amplitude tangent space of the v892 output edit."""
import os
import time

from assets import c010_e9_larm_proxy_partial_axis as prior


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'c2597e3d6191b431851764852db215f0dd6fd6ecf8d126772e085c1982ef90bc'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_isoamplitude_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_ISOAMPLITUDE_FRAME_SENSITIVITY'
STEPS = (.01, .005)
LIMIT = 60


def analyze(reference, factual, axis, anchor, skeleton, mean, std, metric, deps):
    from scipy.optimize import linprog

    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    arm = names.index('LArm')
    dims, entry = slice(3*arm, 3*arm+3), slice(30, 33)
    scale = np.maximum(std, .01)
    relative = prior.prior.relative_logs(reference, factual, mean, std, deps)
    axial = (relative @ axis)[:, None]*axis
    residual = relative-axial
    base_rot = rotation.from_rotvec(reference[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    factual_rot = rotation.from_rotvec(factual[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
    nodes = [skeleton['joint_nodes'][names.index(n)] for n in ('LArm1', 'LHand', 'RHand')]
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)
    origin = np.full(3, anchor['fraction_retained'])

    def edit(weights, dtype):
        motion = factual.astype(dtype, copy=True)
        value = base_rot * rotation.from_rotvec(residual+weights[:, None]*axial)
        motion[entry, dims] = (value.as_rotvec()-mean[dims])/scale[dims]
        return motion

    def measure(motion):
        aa = (motion[:, :141].astype(np.float64)*scale+mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        rot, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](rot, face, metric.DT)
        local = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        wrist = xyz[30:40, 1:]
        amplitude = 100*np.sqrt(np.square(wrist[i]-wrist[j]).sum(-1).mean(0))
        world = {n: np.square(np.diff(xyz, n=n, axis=0)/metric.DT**n).sum(-1)[30-n:33] for n in (1, 2, 3)}
        edited_rot = rotation.from_rotvec(motion[entry, dims].astype(np.float64)*scale[dims]+mean[dims])
        pose = (factual_rot.inv()*edited_rot).magnitude()
        return dict(amplitude=amplitude, seam=np.asarray(local[:3].mean()), local=local[:6], pose=pose,
                    **{f'D{n}': value for n, value in world.items()})

    fact, root, continuous = map(measure, (factual, edit(origin, np.float32), edit(origin, np.float64)))
    expected = anchor['profiles']['partial']
    pair.require(np.allclose(root['amplitude'], expected['wrist_rms_cm'], atol=2e-9, rtol=0)
                 and abs(root['seam']-expected['left_seam_d3']) < 1e-8
                 and np.max(np.abs(continuous['amplitude']-root['amplitude'])) < 1e-6, 'Bound v892 finite origin')
    gradients = []
    for step in STEPS:
        probes = [(measure(edit(origin+step*d, np.float64)), measure(edit(origin-step*d, np.float64))) for d in np.eye(3)]
        gradients.append({key: np.stack([(plus[key]-minus[key])/(2*step) for plus, minus in probes], axis=-1) for key in root})
    coarse, fine = gradients
    pair.require(all(np.allclose(coarse[key], fine[key], atol=2e-7, rtol=1e-6) for key in fine)
                 and np.all(fine['amplitude'][1] == 0) and all(np.all(fine[f'D{n}'][:, 2] == 0) for n in (1, 2, 3)),
                 'Two-step agreement and right wrist')
    amplitude = fine['amplitude'][0]
    seam = fine['seam']
    pair.require(np.linalg.norm(amplitude) > 1e-6 and np.linalg.norm(seam) > 1, 'Resolved amplitude and seam gradients')
    tangent = seam - amplitude*(amplitude @ seam)/(amplitude @ amplitude)
    exit_levels = np.column_stack((root['local'][3:]-fact['local'][3:], (root['D3']-fact['D3'])[3:, :2])).T
    exit_gradients = np.concatenate((fine['local'][None, 3:], fine['D3'][3:, :2].transpose(1, 0, 2)), axis=0)
    constraints = [seam/np.linalg.norm(seam)]
    for level, gradient in zip(exit_levels, exit_gradients):
        pair.require(np.all(np.abs(level) > 1e-8) and np.sum(level == level.max()) == 1 and level.max() > 0,
                     'Resolved positive support and unique exit peak')
        for row in (gradient[level > 0].sum(0), gradient[level.argmax()]):
            constraints.append(row/np.linalg.norm(row))
    matrix = np.asarray(constraints)
    fit = linprog([0, 0, 0, -1], A_ub=np.column_stack((matrix, np.ones(len(matrix)))), b_ub=np.zeros(len(matrix)),
                  A_eq=[[*(amplitude/np.linalg.norm(amplitude)), 0]], b_eq=[0], bounds=[(-1, 1)]*3+[(0, 1)], method='highs')
    pair.require(fit.success, 'Directional feasibility solver')
    direction, margin = fit.x[:3], float(fit.x[3])
    pair.require(abs(amplitude @ direction) < 1e-9 and np.max(matrix @ direction+margin) < 1e-8, 'Primal direction readback')

    def directional(vector):
        d3 = exit_gradients @ vector
        return dict(direction=vector.tolist(), amplitude_cm=(fine['amplitude']@vector).tolist(), seam=float(seam @ vector),
                    exit_d3_endpoints=d3.tolist(), exit_d3_sums=[float(row[level > 0].sum()) for row, level in zip(d3, exit_levels)],
                    exit_d3_peaks=[float(row[level.argmax()]) for row, level in zip(d3, exit_levels)],
                    pose_rad=(fine['pose'] @ vector).tolist(),
                    world_energy={f'D{n}': (fine[f'D{n}']@vector).tolist() for n in (1, 2, 3)})

    pair.require(np.linalg.norm(tangent) > 1e-6, 'Resolved seam tangent')
    return dict(root_fraction=origin.tolist(), metrics=['left angular', 'left elbow', 'left wrist'], exit_endpoints=[33, 34, 35],
        exit_d3_levels=exit_levels.tolist(), gradient={key: val.tolist() for key, val in fine.items()},
        gradient_max_disagreement={key: float(np.max(np.abs(coarse[key]-fine[key]))) for key in fine},
        normalized_margin=margin, joint_direction=directional(direction),
        seam_only_direction=directional(-tangent/np.max(np.abs(tangent))), hypothesis_supported=margin >= 1e-4)


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v892')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=oracle.transfer.CASE, samples=1, frames=[30, 31, 32],
        controls=['factual complete own history', 'v892 uniform root'], central_steps=STEPS, probes=12, limit_seconds=LIMIT,
        hypothesis='At the v892 root, an equal-amplitude direction in [-1,1]^3 strictly decreases seam D3 and all angular/elbow/wrist D3 exit positive sums and peaks with normalized margin at least 1e-4.',
        costs=['bilateral amplitude, LArm pose, local D3 and all affected world D1/D2/D3 energy derivatives', 'right wrist and exact expression invariant'],
        cpu_threads=1, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, anchor, active-set resolution, numerical agreement or time failure. Preserve STOP.'))
    try:
        for key in prior.INHERITED:
            pair.read_bound(state[key])
        states = {892: state}
        for version in range(891, 834, -1):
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
        result = analyze(reference, own, axis, med.bound_json(state['result']), skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_PROXY_ISOAMPLITUDE_FRAME_SENSITIVITY', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
