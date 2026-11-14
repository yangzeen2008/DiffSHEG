"""Bound the world-wrist pose cost of switching to right-arm history."""

import os
import time

from assets import c010_e9_right_history_world_wrist_d3_vector as prior


pair, med, joint, warm = prior.pair, prior.med, prior.joint, prior.warm
admission, scores = prior.admission, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
REGIONS, LIMIT = prior.REGIONS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '670aa6910580d507874854f35c8aabe0a80dd4f86115b0f668b6184573c4f8b8'
OUT = ROOT / 'logs/c010_fm_e9_right_history_world_wrist_position_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_WORLD_WRIST_POSITION_BOUND'


def two_sphere_range(baseline, own, right, cost_base, cost_own, np):
    axis, shift = own-baseline, right-baseline
    length_sq = float(axis@axis)
    pair.require(length_sq > 0., 'Distinct reference position vectors')
    target_projection = (cost_base + length_sq - cost_own)/(2*length_sq)*axis
    free_radius_sq = cost_base - float(target_projection@target_projection)
    transverse = shift - float(shift@axis)/length_sq*axis
    transverse_norm = float(np.linalg.norm(transverse))
    pair.require(free_radius_sq > 0. and transverse_norm > 0., 'Nondegenerate common-target intersection')
    radius = np.sqrt(free_radius_sq)
    center = cost_base + float(shift@shift) - 2*float(shift@target_projection)
    half = 2*radius*transverse_norm
    bounds = [float(center-half), float(center+half)]
    witnesses = []
    for sign in (1., -1.):
        target = target_projection + sign*radius*transverse/transverse_norm
        distances = [float((target-delta)@(target-delta)) for delta in (np.zeros_like(axis),axis,shift)]
        pair.require(np.allclose(distances[:2], [cost_base,cost_own], rtol=1e-12, atol=1e-9),
                     'Witness reproduces both published costs')
        witnesses.append(distances[2])
    pair.require(bounds[0] >= 0. and np.allclose(witnesses,bounds,rtol=1e-12,atol=1e-9), 'Witness attains right-history range')
    return bounds, witnesses


def analyze(trajectories, stats, skeleton, published, d3_bounds, deps):
    np = deps['np']
    support = deps['support']('cold_start', 0)
    masks = {r: support['masks'][r].numpy() for r in REGIONS}
    endpoints = support['endpoints'][support['masks']['seam']].tolist()
    counts = {r: int(mask.sum()) for r, mask in masks.items()}
    pair.require(counts == dict(full=60,seam=3,interior=57) and endpoints == [30,40,50] and
                 not (masks['seam'] & masks['interior']).any() and
                 np.array_equal(masks['full'], masks['seam'] | masks['interior']), 'Original position supports')
    own = trajectories[OWN]
    pair.require(all(np.array_equal(m[:30], own[:30]) and np.array_equal(m[:,141:], own[:,141:])
                     for m in trajectories.values()), 'Fixed prefix and face')
    nodes = [skeleton['joint_nodes'][deps['names'].index(hand)] for hand in ('LHand', 'RHand')]
    positions = {}
    for name, motion in trajectories.items():
        angles = (motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
        positions[name] = deps['fk'](angles, skeleton)[2][:,nodes]*100

    rows = {}
    for i, (side, hand) in enumerate((('left','LeftHand'), ('right','RightHand'))):
        known = {}
        for region in REGIONS:
            field = f'position_RMS_error_cm/{region}/{hand}'
            base_rms = published['oracle_packet']['world_hand_errors'][field]
            own_rms = base_rms + published['costs']['history_propagation']['world_hand_errors/'+field]
            known[region] = {BASE:base_rms**2, OWN:own_rms**2}
        regional = {}
        for region in ('seam','interior'):
            b,o,r = (positions[name][masks[region],i].ravel()/np.sqrt(counts[region]) for name in (BASE,OWN,RIGHT))
            regional[region] = two_sphere_range(b,o,r,known[region][BASE],known[region][OWN],np)
        for name in (BASE,OWN):
            expected = sum(counts[r]*known[r][name] for r in regional)/counts['full']
            pair.require(np.isclose(expected,known['full'][name],rtol=1e-12,atol=1e-9), 'Published position support closure')
        full = [sum(counts[r]*regional[r][0][k] for r in regional)/counts['full'] for k in range(2)]
        regional['full'] = (full,full)
        rows[side] = {}
        for region, (bounds,witnesses) in regional.items():
            rms = np.sqrt(bounds).tolist()
            mse_deltas = {name:[x-cost for x in bounds] for name,cost in known[region].items()}
            rows[side][region] = dict(
                reference_mse_cm2=known[region], right_mse_bounds_cm2=bounds, right_rms_bounds_cm=rms,
                witness_mse_cm2=witnesses, right_minus_endpoint_mse_cm2=mse_deltas,
                right_minus_endpoint_rms_cm={name:[x-np.sqrt(cost) for x in rms] for name,cost in known[region].items()},
                signs={name:'lower' if hi < 0 else 'higher' if lo > 0 else 'unresolved'
                       for name,(lo,hi) in mse_deltas.items()})
    anchored = {}
    for side, comparator in (('left',OWN), ('right',BASE)):
        pair.require(d3_bounds['anchored_seam'][side]['sign'] == 'lower', 'Verified v937 D3 direction')
        anchored[side] = rows[side]['seam']['signs'][comparator]
    return dict(rows=rows, support_counts=counts, seam_endpoints=endpoints, anchored_seam_position_sign=anchored,
                hypothesis_supported=all(sign == 'lower' for sign in anchored.values()),
                face_exact=True, first_30_exact=True, scope='Exact joint position-only bounds for disjoint supports and shared targets.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v937 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_world_wrist_position.py'),
        contract=state['contract'], case='04000/1234', regions=REGIONS,
        hypothesis='The two comparisons with certified D3 vector seam gains also preserve seam wrist position MSE for every compatible target.',
        controls='Three bound open predictions, same draws, original pose supports and two published RMS position distances per region.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        d3_bounds = med.bound_json(state['result'])
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(22):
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
        result = analyze(trajectories, stats, skeleton, published, d3_bounds, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_WORLD_WRIST_POSITION_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
