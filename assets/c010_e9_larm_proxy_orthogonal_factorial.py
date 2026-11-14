"""Separate the residual LArm rotation from the surrounding motion in v890."""
import os
import time

from assets import c010_e9_larm_proxy_overshoot as prior
from assets.c010_e9_real_warm_larm_direction import relative_logs


pair, med, joint = prior.pair, prior.med, prior.joint
ROOT, CURRENT = prior.ROOT, prior.CURRENT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '6fd7216746318d2beb007fef13a5117c1fbd783f9ce0c1e60f694ea5ae885104'
OUT = ROOT / 'logs/c010_fm_e9_larm_proxy_orthogonal_factorial_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_LARM_PROXY_ORTHOGONAL_BACKGROUND_FACTORIAL'
LIMIT = 60


def analyze(reference, factual, axis, anchor, skeleton, mean, std, metric, deps):
    np, torch, names, rotation = (deps[k] for k in ('np', 'torch', 'names', 'Rotation'))
    index = names.index('LArm')
    dims = slice(3 * index, 3 * index + 3)
    entry = slice(30, 33)
    scale = np.maximum(std, .01)
    delta = relative_logs(reference, factual, mean, std, deps)
    residual = delta - (delta @ axis)[:, None] * axis
    base_rot = rotation.from_rotvec(reference[entry, dims].astype(np.float64) * scale[dims] + mean[dims])
    orthogonal = reference.copy()
    orthogonal[entry, dims] = ((base_rot * rotation.from_rotvec(residual)).as_rotvec() - mean[dims]) / scale[dims]
    background = factual.copy()
    background[entry, dims] = reference[entry, dims]
    both = background.copy()
    both[entry, dims] = orthogonal[entry, dims]
    sides = np.ones(reference.shape[1], dtype=bool)
    sides[dims] = False
    pair.require(np.array_equal(reference[:30], factual[:30]) and np.array_equal(reference[:, 141:], factual[:, 141:])
                 and np.array_equal(orthogonal[:, sides], reference[:, sides]) and np.array_equal(both[:, sides], factual[:, sides])
                 and np.array_equal(orthogonal[33:], reference[33:]) and np.array_equal(both[33:], factual[33:])
                 and all(row.dtype == np.float32 for row in (reference, orthogonal, background, both)), 'Frozen prefix, expression and edit support')
    node_names = ('LArm1', 'LHand', 'RHand')
    nodes = [skeleton['joint_nodes'][names.index(name)] for name in node_names]
    arms = list(deps['groups'](names)[0]['left_arm'])
    norm = dict(mean_axis_angle=mean, std_axis_angle=std, face_mean=np.zeros(51), face_std=np.ones(51))
    i, j = np.triu_indices(10, 1)
    rows, pair_energy, positions = {}, {}, {}
    for key, motion in dict(reference=reference, orthogonal=orthogonal, background=background, both=both).items():
        aa = (motion[:, :141].astype(np.float64) * scale + mean).reshape(len(motion), 47, 3)
        xyz = deps['fk'](aa, skeleton)[2][:, nodes]
        positions[key] = xyz
        wrist = 100 * (xyz[i+30, 1:] - xyz[j+30, 1:])
        power = np.square(wrist).sum(-1)
        pair_energy[key] = power[:, 0]
        local, face = deps['physical'](torch.from_numpy(motion[None, 27:].astype(np.float64)), **norm)
        angular, _ = deps['temporal'](local, face, metric.DT)
        d3 = angular[2][0, :, arms].square().sum(-1).mean(-1).numpy()
        world = {f'D{n}': (np.diff(xyz, n=n, axis=0) / metric.DT**n).tolist() for n in (1, 2, 3)}
        rows[key] = dict(wrist_rms_cm=np.sqrt(power.mean(0)).tolist(), local_d3_endpoints_30_to_59=d3.tolist(),
                         local_seam_max_angle_rad=float(torch.linalg.vector_norm(angular[0][0, 2, arms], dim=-1).max() * metric.DT),
                         world_vectors=world)
    for key, old in (('reference', 'reference'), ('both', 'residual')):
        pair.require(np.allclose(rows[key]['wrist_rms_cm'], anchor['rows'][old]['wrist_rms_cm'], rtol=0, atol=2e-9)
                     and np.allclose(rows[key]['local_d3_endpoints_30_to_59'][:10], anchor['rows'][old]['local_d3_endpoints_30_to_39'],
                                     rtol=1e-12, atol=1e-8), 'v890 reference readback')
    pair.require(np.array_equal(positions['reference'][:, 2], positions['orthogonal'][:, 2])
                 and np.array_equal(positions['background'][:, 2], positions['both'][:, 2]), 'Right wrist invariant under orthogonal toggle')
    base = pair_energy['reference']
    bg, ortho, full = (pair_energy[key] - base for key in ('background', 'orthogonal', 'both'))
    effects = dict(background=bg, orthogonal=ortho, interaction=full-bg-ortho, both=full,
                   orthogonal_given_background=full-bg)
    partitions = dict(early=(j < 3), between=(i < 3) & (j >= 3), late=(i >= 3))
    summary = {key: dict(total=float(x.mean()), **{n: float(x[mask].sum()/45) for n, mask in partitions.items()})
               for key, x in effects.items()}
    full_total = summary['both']['total']
    pair.require(abs(full_total - anchor['pair_contributions']['residual']['total']) < 1e-9, 'v890 amplitude effect')
    checks = dict(background_retains_half=bool(summary['background']['total'] > .5*full_total),
                  orthogonal_retains_less_than_half=bool(summary['orthogonal']['total'] < .5*full_total))
    return dict(rows=rows, nodes=node_names, pair_effects=summary, frame_pairs=list(zip((i+30).tolist(), (j+30).tolist())),
                pair_effects_per_pair={key: value.tolist() for key, value in effects.items()},
                checks=checks, hypothesis_supported=all(checks.values()))


def main():
    started = time.monotonic()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_rhand_suffix_channel_oracle as oracle
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA, 'Frozen v890')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT
                 and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source_sha256=SOURCE_SHA, current_sha256=state['current_sha256'],
        implementation_sha256=pair.file_hash(__file__), case=oracle.transfer.CASE, frame_pairs=45,
        controls=['reference', 'orthogonal', 'background', 'both'], factors=['LArm orthogonal at 30–32', 'all remaining output differences'],
        hypothesis='Background alone retains >50% of excess squared wrist amplitude and orthogonal alone retains <50%.',
        costs=['bilateral wrist amplitude, left-arm local D3 and seam angle, all world D1/D2/D3 for elbow and wrists', 'expression and committed prefix invariants'],
        cpu_threads=1, limit_seconds=LIMIT, full_model_calls=0, label_reads=0, training_steps=0, transfer_bytes=0,
        stop='Binding, invariance or time failure. Preserve STOP.'))
    try:
        for key in prior.prior.finite.INHERITED:
            pair.read_bound(state[key])
        states = {890: state}
        for version in range(889, 834, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np = deps['np']
        info = pair.admission()
        base, own, _ = oracle.load_pair(info, oracle.transfer.CASE, oracle.transfer.OUT, states[835]['generation'],
                                       med.current_run.OUT, states[838]['generation'], np)
        reference = np.concatenate((own[:30], base[30:]), axis=0)
        saved = np.load(pair.read_bound(states[839]['diagnostic_capture_bindings']['03000']), allow_pickle=False)
        pair.require(np.array_equal(reference, saved), 'Exact v839 oracle')
        audit = med.bound_json(states[845]['partial_target_free'])
        mean, std = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'], bytes=(ROOT/row['path']).stat().st_size)),
                             allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(oracle.transfer.SOURCE), deps['names'], np)
        anchor = med.bound_json(state['result'])
        axis = np.asarray(med.bound_json(states[889]['result'])['axis'])
        result = analyze(reference, own, axis, anchor, skeleton, mean, std, metric, deps)
        pair.require(time.monotonic()-started <= LIMIT and not deps['torch'].cuda.is_initialized(), 'Bounded CPU only')
        pair.save(OUT/'result.json', dict(status='COMPLETE_LARM_PROXY_ORTHOGONAL_BACKGROUND_FACTORIAL', **result,
            seconds=round(time.monotonic()-started, 3), quality_rows=0, label_reads=0, full_model_calls=0, training_steps=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-started, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
