"""Bound right-arm target pose costs of the fixed hand-orientation compensation."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as prior


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '908c2893038116edd64ff0dc6d91221f17a3d791688328f9241b935eb896afad'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_locked_pose_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_POSE_BOUND'


def analyze(trajectories, stats, skeleton, witness, locked, published, angular_bound, deps):
    np, torch, rotation = deps['np'], deps['torch'], deps['Rotation']
    names = deps['names']
    arm = list(deps['groups'](names)[0]['right_arm'])
    joints = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    mean, scale = stats[0],np.maximum(stats[1],.01)
    motion = trajectories[RIGHT].astype(np.float64)
    original = (motion[:,:141]*scale+mean).reshape(60,47,3)
    ik = original.copy()
    for frame in FRAMES:
        delta = np.asarray(witness['frames'][str(frame)]['local_increment_rad'])
        ik[frame,joints] = (rotation.from_rotvec(original[frame,joints])*rotation.from_rotvec(delta)).as_rotvec()
    frames = list(FRAMES)
    compensated = ik.copy()
    compensated[frames,hand_id] = (rotation.from_rotvec(original[frames,hand_id])*
        rotation.from_rotvec(np.asarray(locked['hand_correction_rotvec_rad']))).as_rotvec()
    _, old_world, _ = deps['fk'](original,skeleton)
    _, _, ik_pos = deps['fk'](ik,skeleton)
    _, lock_world, lock_pos = deps['fk'](compensated,skeleton)
    pair.require(np.array_equal(ik_pos[:,hand],lock_pos[:,hand]) and
                 np.allclose(old_world[:,hand],lock_world[:,hand],rtol=0,atol=1e-12), 'v954 wrist and orientation replay')

    def normalized(angles, ids):
        result = motion.copy()
        for idx in ids:
            dims = slice(3*idx,3*(idx+1))
            result[frames,dims] = (angles[frames,idx]-mean[dims])/scale[dims]
        return result

    support = deps['support']('cold_start',0)
    interior = support['masks']['interior'].numpy()
    seam = support['masks']['seam'].numpy()
    suffix = interior & (support['endpoints'].numpy()>=30)
    pair.require((int(interior.sum()),int(suffix.sum()),int(seam.sum()),len(arm))==(57,27,3,4), 'Original pose supports')
    norm = dict(mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
    mats = {}
    for name, values in {**trajectories,'ik':normalized(ik,joints),
                         'locked':normalized(compensated,(*joints,hand_id))}.items():
        local,_ = deps['physical'](torch.from_numpy(values[None].astype(np.float64)),**norm)
        mats[name] = local[0][:,arm]
    pair.require(all(torch.equal(mats[RIGHT][seam],mats[name][seam]) for name in ('ik','locked')),
                 'Identical seam poses')
    pair.require(torch.equal(mats[BASE][:30],mats[OWN][:30]), 'Common published pose prefix')

    def distances(a,b):
        relative = mats[a].transpose(-1,-2)@mats[b]
        return deps['rotation_log'](relative).norm(dim=-1).numpy()

    field = 'component_mse/gesture_pose'
    packet = published['oracle_packet']
    prefix = packet['segment_errors']['gesture_pose/first_0:30/right_arm']
    costs = {}
    for region,n in (('interior',57),('full',60),('seam',3)):
        key = f'{field}/{region}/right_arm'
        base = packet['native173'][key]
        own = base+published['costs']['history_propagation']['native173/'+key]
        costs[region] = {BASE:base,OWN:own}
    for name in (BASE,OWN):
        pair.require(np.isclose(costs['full'][name],(57*costs['interior'][name]+3*costs['seam'][name])/60,
                                rtol=1e-12,atol=1e-10), 'Published pose support closure')
    suffix_cost = {k:(57*v-30*prefix)/27 for k,v in costs['interior'].items()}
    pair.require(min(suffix_cost.values())>0, 'Positive suffix target costs')
    variants = (RIGHT,'ik','locked')
    rms_bounds = {}
    for name in variants:
        rms_bounds[name] = {}
        for region,mask,known in (('suffix',suffix,suffix_cost),('interior',interior,costs['interior']),
                                  ('full',support['masks']['full'].numpy(),costs['full'])):
            bands = []
            for ref,cost in known.items():
                separation = float(np.sqrt(np.square(distances(name,ref)[mask]).mean()))
                bands.append((abs(np.sqrt(cost)-separation),np.sqrt(cost)+separation))
            lo,hi = max(a for a,_ in bands),min(b for _,b in bands)
            pair.require(0<=lo<=hi, 'Feasible geodesic RMS bounds')
            rms_bounds[name][region] = [float(lo),float(hi)]
        lo,hi = rms_bounds[name]['suffix']
        via_prefix = np.sqrt((27*np.square([lo,hi])+30*prefix)/57)
        band = rms_bounds[name]['interior']
        band[:] = [float(max(band[0],via_prefix[0])),float(min(band[1],via_prefix[1]))]
        pair.require(0<band[0]<=band[1] and 0<rms_bounds[name]['full'][0], 'Positive conversion denominators')

    rows = {}
    for label,before,after in (('ik_vs_original',RIGHT,'ik'),('locked_vs_ik','ik','locked'),
                               ('locked_vs_original',RIGHT,'locked')):
        d = distances(before,after)
        unchanged = torch.eq(mats[before],mats[after]).all(dim=-1).all(dim=-1).numpy()
        d[unchanged] = 0.
        pair.require(not d[~suffix].any(), 'Pose changes restricted to later interior')
        step = float(np.sqrt(np.square(d[suffix]).mean()))
        a,b = rms_bounds[before]['suffix'],rms_bounds[after]['suffix']
        # |x²-y²| <= d(x,y)*(x+y), in the product geodesic metric.
        raw = [max(b[0]**2-a[1]**2,-step*(a[1]+b[1])),
               min(b[1]**2-a[0]**2,step*(a[1]+b[1]))]
        regions = {}
        for region,n in (('interior',57),('full',60)):
            mse = [float(x*27/n) for x in raw]
            denom = [rms_bounds[before][region][i]+rms_bounds[after][region][i] for i in (0,1)]
            direct = step*np.sqrt(27/n)
            rms = [max(-direct,min(mse[0]/denom[0],mse[0]/denom[1])),
                   min(direct,max(mse[1]/denom[0],mse[1]/denom[1]))]
            pair.require(mse[0]<=mse[1] and rms[0]<=rms[1], 'Ordered paired pose bounds')
            regions[region] = dict(mse_change_bounds_rad2=mse,rms_change_bounds_rad=[float(x) for x in rms])
        regions['seam'] = dict(mse_change_bounds_rad2=[0.,0.],rms_change_bounds_rad=[0.,0.])
        rows[label] = dict(regions=regions,edited_pair_count=int(np.count_nonzero(d)),
                           max_pose_displacement_rad=float(d.max()),suffix_rms_displacement_rad=step)
    return dict(rows=rows,reference_target_rms_bounds_rad=rms_bounds,seam_exact=True,wrist_exact=True,
                right_arm_angular_interior_bounds_rad2_s6=angular_bound['rows']['locked_vs_original']['interior_bounds_rad2_s6'],
                wrist_interior_d3_error_change_bounds_m2_s6=locked['wrist_interior_d3_error_change_bounds_m2_s6'],
                wrist_next_amplitude_error_change_cm=locked['wrist']['next']['rms_change_cm'],
                hypothesis_supported=rows['locked_vs_original']['regions']['full']['rms_change_bounds_rad'][1]<0.001)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v955 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_locked_pose_bound.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), regions=('interior','full','seam'),
        hypothesis='The worst-case right-arm full-pose RMS degradation of the frozen locked IK is smaller than 0.001 rad.',
        controls='Replay v950 and v954 increments. Bound paired pose changes by product SO(3) triangle inequalities using v839 interior and shared-prefix scores.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        angular_bound = med.bound_json(state['result'])
        packet = med.bound_json(state['source_state'])
        locked = med.bound_json(packet['result'])
        for _ in range(4):
            packet = med.bound_json(packet['source_state'])
        witness = med.bound_json(packet['result'])
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(40):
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
        result = analyze(trajectories, stats, skeleton, witness, locked, published, angular_bound, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_POSE_BOUND', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
