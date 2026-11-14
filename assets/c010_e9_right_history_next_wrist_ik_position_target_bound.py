"""Bound the wrist position error change of the frozen four-frame IK edit."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_angular_prefix_bound as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '9b2930e611d10d1ca3e10db075452cd86ecbe382c944d50867c9be26f3f9e0c2'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_position_target_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_POSITION_TARGET_BOUND'


def analyze(trajectories, stats, skeleton, witness, published, angular, right_cost, deps):
    np, rotation = deps['np'], deps['Rotation']
    names = deps['names']
    joints = [names.index(name) for name in JOINTS]
    hand = skeleton['joint_nodes'][names.index('RHand')]
    before = {name:(motion[:,:141].astype(np.float64)*np.maximum(stats[1],.01)+stats[0]).reshape(60,47,3)
              for name,motion in trajectories.items()}
    after = before[RIGHT].copy()
    for frame in FRAMES:
        original = rotation.from_rotvec(after[frame,joints])
        delta = np.asarray(witness['frames'][str(frame)]['local_increment_rad'])
        after[frame,joints] = (original*rotation.from_rotvec(delta)).as_rotvec()
    positions = {name:deps['fk'](angles,skeleton)[2][:,hand]*100
                 for name,angles in {**before,'edited':after}.items()}
    fixed = np.ones(60,dtype=bool)
    fixed[list(FRAMES)] = False
    pair.require(np.array_equal(positions[RIGHT][fixed],positions['edited'][fixed]), 'Exact fixed wrist coordinates')
    peak_move = float(np.linalg.norm(positions['edited']-positions[RIGHT],axis=1).max())
    pair.require(np.isclose(peak_move,.05,rtol=0,atol=1e-7), 'Frozen v950 edit parity')
    masks = {name:mask.numpy() for name,mask in deps['support']('cold_start',0)['masks'].items()}
    n = {name:int(mask.sum()) for name,mask in masks.items()}
    pair.require(n==dict(full=60,seam=3,interior=57) and np.all(fixed[masks['seam']]), 'Original position support')
    costs = {}
    for region in n:
        key = f'position_RMS_error_cm/{region}/RightHand'
        base = published['oracle_packet']['world_hand_errors'][key]
        own = base+published['costs']['history_propagation']['world_hand_errors/'+key]
        costs[region] = [base**2,own**2]
        pair.require(np.allclose(costs[region],[right_cost[region]['reference_mse_cm2'][k] for k in (BASE,OWN)],
                                 rtol=1e-12,atol=1e-9), 'v938 reference parity')
    pair.require(np.allclose(costs['full'],(57*np.asarray(costs['interior'])+3*np.asarray(costs['seam']))/60,
                             rtol=1e-12,atol=1e-9), 'Published support closure')
    m = masks['interior']
    b,o,r,e = (positions[k][m].ravel()/np.sqrt(n['interior']) for k in (BASE,OWN,RIGHT,'edited'))
    axis = o-b
    shift = e-r
    separation = float(axis@axis)
    pair.require(separation>0, 'Distinct full-history positions')
    cost_base,cost_own = costs['interior']
    projection = (cost_base+separation-cost_own)/(2*separation)*axis
    radius_sq = cost_base-float(projection@projection)
    tangent = shift-(float(shift@axis)/separation)*axis
    norm = float(np.linalg.norm(tangent))
    pair.require(radius_sq>0 and norm>0, 'Nondegenerate position intersection')
    radius = np.sqrt(radius_sq)
    center = float((e-b)@(e-b)-(r-b)@(r-b)-2*projection@shift)
    half = 2*radius*norm
    bounds = [float(center-half),float(center+half)]
    witnesses = []
    for sign in (1,-1):
        target = b+projection+sign*radius*tangent/norm
        base_own = [float(np.square(p-target).sum()) for p in (b,o)]
        original,edited = (float(np.square(p-target).sum()) for p in (r,e))
        pair.require(np.allclose(base_own,costs['interior'],rtol=1e-12,atol=1e-9), 'Both endpoint costs reproduced')
        witnesses.append(dict(original_mse_cm2=original,edited_mse_cm2=edited,mse_change_cm2=edited-original))
    pair.require(np.allclose(bounds,[w['mse_change_cm2'] for w in witnesses],rtol=1e-10,atol=1e-9),
                 'Extremal changes attained')
    rows = {}
    for region, delta in (('interior',bounds),('full',[x*57/60 for x in bounds]),('seam',[0.,0.])):
        old_lo,old_hi = right_cost[region]['right_mse_bounds_cm2']
        new_lo = max(0.,old_lo+delta[0])
        new_hi = old_hi+delta[1]
        denom_lo = np.sqrt(old_lo)+np.sqrt(new_lo)
        denom_hi = np.sqrt(old_hi)+np.sqrt(new_hi)
        pair.require(denom_lo>0, 'Positive RMS conversion denominator')
        rms = [float(min(delta[0]/denom_lo,delta[0]/denom_hi)),
               float(max(delta[1]/denom_lo,delta[1]/denom_hi))]
        rows[region] = dict(mse_change_bounds_cm2=delta,rms_change_outer_bounds_cm=rms,
                            original_mse_bounds_cm2=[old_lo,old_hi],edited_mse_outer_bounds_cm2=[new_lo,new_hi])
    return dict(rows=rows,extremal_witnesses=witnesses,max_wrist_shift_cm=peak_move,seam_exact=True,
                angular_interior_error_change_bounds_rad2_s6=angular['interior_error_change_bounds_rad2_s6'],
                wrist_interior_d3_error_change_bounds_m2_s6=angular['wrist_interior_error_change_bounds_m2_s6'],
                wrist_next_amplitude_error_change_cm=angular['wrist_next_rms_change_cm'],
                hypothesis_supported=bounds[1]<=0)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v952 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_position_target_bound.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=JOINTS, regions=('interior','full','seam'),
        hypothesis='The frozen IK edit does not increase wrist position target MSE for any target consistent with both published full-history costs.',
        controls='Replay frozen v950 increments and use the original position metric supports. Certify signed error differences via two common-target spheres; validate endpoint witnesses.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        previous_result = med.bound_json(state['result'])
        v950 = med.bound_json(med.bound_json(state['source_state'])['source_state'])
        witness = med.bound_json(v950['result'])
        v938 = state
        for _ in range(14):
            v938 = med.bound_json(v938['source_state'])
        right_cost = med.bound_json(v938['result'])['rows']['right']
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(37):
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
        result = analyze(trajectories, stats, skeleton, witness, published, previous_result, right_cost, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_POSITION_TARGET_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
