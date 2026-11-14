"""Bound changes in world-wrist D3 vector error without target directions."""

import os
import time

from assets import c010_e9_right_history_world_wrist_d3 as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission, scores = prior.admission, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
REGIONS, LIMIT = prior.REGIONS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = 'd1899711bcccbdf562436b7762ddc7381eb63c13083342c7893f8abbea515a5f'
OUT = ROOT / 'logs/c010_fm_e9_right_history_world_wrist_d3_vector_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WORLD_WRIST_D3_VECTOR_BOUND'


def comparison(vectors, reference, radii, counts, np):
    right, control = vectors[RIGHT], vectors[reference]
    centers = {region: float(right[region]@right[region] - control[region]@control[region])
               for region in ('seam', 'interior')}
    displacements = {region: right[region] - control[region] for region in centers}
    targets = {}
    for region, diff in displacements.items():
        norm = float(np.linalg.norm(diff))
        pair.require(norm > 0, 'Distinct D3 vectors on each support')
        targets[region] = radii[region]*diff/norm

    def evaluate(region, target):
        res = right[region] - target
        base = control[region] - target
        return float(res@res - base@base)

    rows = {}
    for region, center in centers.items():
        half = 2*float(targets[region]@displacements[region])
        rows[region] = dict(bounds=[center-half, center+half], center=center, direction_half_width=half,
                            witness=[evaluate(region, target) for target in (targets[region], -targets[region])])
    full_target = np.concatenate([targets[region]*np.sqrt(counts[region]/counts['full'])
                                  for region in ('seam', 'interior')])
    center, half = (sum(counts[r]*rows[r][key] for r in centers)/counts['full']
                    for key in ('center', 'direction_half_width'))
    rows['full'] = dict(bounds=[center-half, center+half], center=center, direction_half_width=half,
                        witness=[evaluate('full', target) for target in (full_target, -full_target)])
    for row in rows.values():
        pair.require(np.allclose(row['bounds'], row['witness'], rtol=1e-12, atol=1e-8), 'Witness matches analytic bounds')
        lo, hi = row['bounds']
        row['sign'] = 'lower' if hi < 0 else 'higher' if lo > 0 else 'unresolved'
    return rows


def analyze(trajectories, stats, skeleton, target, metric, deps):
    np = deps['np']
    support = deps['support']('cold_start', 3)
    masks = {region: support['masks'][region].numpy() for region in REGIONS}
    counts = {region: int(mask.sum()) for region, mask in masks.items()}
    pair.require(counts == target['support_counts'] and counts == dict(full=57, seam=9, interior=48) and
                 not (masks['seam'] & masks['interior']).any() and
                 np.array_equal(masks['full'], masks['seam'] | masks['interior']), 'v936 support partition')
    own = trajectories[OWN]
    pair.require(all(np.array_equal(motion[:30], own[:30]) and
                     np.array_equal(motion[:, 141:], own[:, 141:]) for motion in trajectories.values()),
                 'Shared first 30 frames and expression')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    d3 = {}
    for name, motion in trajectories.items():
        angles = (motion[:, :141].astype(np.float64)*np.maximum(stats[1], .01)+stats[0]).reshape(60,47,3)
        position = deps['fk'](angles, skeleton)[2][:, nodes]
        d3[name] = np.diff(position, n=3, axis=0)/metric.DT**3

    results = {}
    for i, side in enumerate(('left', 'right')):
        anchor = target['rows'][side]
        vectors = {}
        for name, values in d3.items():
            regional = {r: values[masks[r], i].ravel()/np.sqrt(counts[r]) for r in ('seam','interior')}
            regional['full'] = np.concatenate([regional[r]*np.sqrt(counts[r]/counts['full']) for r in ('seam','interior')])
            pair.require(all(abs(np.linalg.norm(v)-anchor[r]['prediction_rms_m_s3'][name]) <= prior.TOLERANCE
                             for r,v in regional.items()), 'v936 prediction RMS parity')
            vectors[name] = regional
        radii = {}
        for region in REGIONS:
            band, = anchor[region]['target_intervals_m_s3']
            radii[region] = band[1]
        # The joint regional maxima give an outer bound even if the resulting full norm slightly exceeds its band.
        outer_full = np.sqrt(sum(counts[r]*radii[r]**2 for r in ('seam','interior'))/counts['full'])
        pair.require(abs(outer_full-radii['full']) <= prior.TOLERANCE, 'Regional upper radii agree within v936 tolerance')
        results[side] = {name: comparison(vectors, name, radii, counts, np) for name in (BASE, OWN)}
    seam = {side: results[side][name]['seam'] for side, name in (('left', OWN), ('right', BASE))}
    return dict(rows=results, support_counts=counts, anchored_seam=seam, first_30_exact=True, face_exact=True,
                hypothesis_supported=all(row['sign'] == 'lower' for row in seam.values()),
                scope='Norm-only vector bounds, using the two regional norm upper endpoints for full support.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v936 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_world_wrist_d3_vector.py'),
        contract=state['contract'], case='04000/1234', regions=REGIONS,
        hypothesis='Both v936 seam RMS gains also decrease vector MSE for every target direction admitted by its norm.',
        controls='Three bound open predictions, same draws, original 57 D3 endpoints and v936 shared target norm bands.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        target = med.bound_json(state['result'])
        previous = state
        for _ in range(21):
            previous = med.bound_json(previous['source_state'])
        evidence = med.bound_json(previous['claim'])['evidence']
        states = {875: med.bound_json(evidence['history_tradeoff']['state'])}
        for version in range(874, 832, -1):
            states[version] = med.bound_json(states[version+1]['source_state'])
        deps = metric._dependencies()
        np, torch = deps['np'], deps['torch']
        rng = torch.get_rng_state()
        info = pair.admission()
        _, _, right, _, receipt = warm.verified_inputs(info, states, np)
        base, own, _ = warm.prior.oracle.load_pair(info, pair.CASE, joint.support.SOURCE, states[833]['new_capture_barrier'],
                                                   med.current_run.factorial.OUT, states[837]['generation'], np)
        trajectories = {BASE:np.concatenate((own[:30], base[30:]), axis=0), OWN:own, RIGHT:right}
        saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']), allow_pickle=False)
        pair.require(np.array_equal(saved, trajectories[BASE]), 'Exact v839 baseline capture')
        audit = med.bound_json(evidence['history']['evidence'])
        plan = med.bound_json(med.bound_json(state['contract'])['result'])
        pair.require(audit['capture'] == receipt and receipt['draws'][1] == plan['design']['draws'] and
                     pair.array_hash(right[40:50]) == plan['design']['native_commit_sha256'], 'Exact open capture identities')
        stats = [np.load(pair.read_bound(dict(path=row['path'], sha256=row['sha256'],
                    bytes=(ROOT / row['path']).stat().st_size)), allow_pickle=False).reshape(141) for row in audit['stats']]
        skeleton = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        result = analyze(trajectories, stats, skeleton, target, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WORLD_WRIST_D3_VECTOR_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
