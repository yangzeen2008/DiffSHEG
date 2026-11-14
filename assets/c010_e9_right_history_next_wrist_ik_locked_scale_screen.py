"""Screen frozen multipliers of a four-frame, orientation-locked wrist IK edit."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_locked_pose_bound as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
from assets import c010_e9_right_history_world_wrist_seam_localization as world_d3
from assets import c010_e9_right_history_wrist_amplitude as amplitude


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '8c810b64e8d346b9d90e54c11bc46851a34b111abf83f2303957aa05ae944f31'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_locked_scale_screen_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_locked_scale_screen_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_SCALE_SCREEN'
FACTORS = (0, .5, 1, 2, 4)
EPS = 1e-10


def position_change(positions, edited, mask, published, np):
    b,o,r,e = (p[mask].ravel()/np.sqrt(mask.sum()) for p in
               (positions[BASE],positions[OWN],positions[RIGHT],edited))
    key = 'position_RMS_error_cm/interior/RightHand'
    base_rms = published['oracle_packet']['world_hand_errors'][key]
    own_rms = base_rms+published['costs']['history_propagation']['world_hand_errors/'+key]
    a,c = base_rms**2,own_rms**2
    axis, delta = o-b,e-r
    length = float(axis@axis)
    projection = (a+length-c)/(2*length)*axis
    radius_sq = a-float(projection@projection)
    free = delta-float(delta@axis)/length*axis
    pair.require(radius_sq>0 and np.linalg.norm(free)>0, 'Feasible original position costs')
    midpoint = float((e+r-2*b)@delta-2*projection@delta)
    half = float(2*np.sqrt(radius_sq)*np.linalg.norm(free))
    return [midpoint-half,midpoint+half]


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation = deps['np'],deps['torch'],deps['Rotation']
    fk = deps['fk']
    names = deps['names']
    joints = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    finger_nodes = [skeleton['joint_nodes'][i] for i in deps['groups'](names)[0]['right_fingers']]
    frames = list(FRAMES)
    mean,scale = stats[0],np.maximum(stats[1],.01)
    aa = {k:(m[:,:141].astype(np.float64)*scale+mean).reshape(60,47,3) for k,m in trajectories.items()}
    original = aa[RIGHT]
    _, world, original_pos = fk(original,skeleton)
    positions = {k:fk(a,skeleton)[2][:,hand]*100 for k,a in aa.items()}
    pose_support = deps['support']('cold_start',0)
    support = deps['support']('cold_start',3)
    pose_inner = pose_support['masks']['interior'].numpy()
    inner,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
    pair.require((int(inner.sum()),int(seam.sum()),int(pose_inner.sum()),len(arm))==(48,9,57,4), 'Original supports')
    prefix = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    packet = published['oracle_packet']
    field = 'gesture_jerk/interior/right_arm'
    baseline_cost = packet['native173']['component_mse/'+field]
    known = np.asarray([baseline_cost,baseline_cost+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    increments = np.asarray([anchors[950]['frames'][str(f)]['local_increment_rad'] for f in frames])
    original_joints = rotation.from_rotvec(original[np.ix_(frames,joints)].reshape(-1,3))
    basis = fk.__globals__['C']

    def physical(motion):
        mats,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        d3,_ = deps['temporal'](mats,face,metric.DT)
        return mats[0][:,arm],d3[2][0].numpy()[:,arm]

    matrices, deriv = {},{}
    for name,motion in trajectories.items():
        matrices[name],deriv[name] = physical(motion)
    vectors = {k:v[inner].ravel()/np.sqrt(48*len(arm)) for k,v in deriv.items()}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                             rtol=1e-12,atol=1e-8), 'v839 baseline parity')
    orig_d3 = np.diff(original_pos[:,hand],n=3,axis=0)/metric.DT**3
    rows = {}
    for factor in FACTORS:
        edited = original.copy()
        if factor:
            edited[np.ix_(frames,joints)] = (original_joints*
                rotation.from_rotvec((factor*increments).reshape(-1,3))).as_rotvec().reshape(4,2,3)
            local,turned,_ = fk(edited,skeleton)
            restore = turned[frames,hand].transpose(0,2,1)@world[frames,hand]
            edited[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        _,rot,positions_edited = fk(edited,skeleton)
        pair.require(np.allclose(rot[:,hand],world[:,hand],rtol=0,atol=1e-12), 'Original world hand orientation')
        displacements = np.linalg.norm(positions_edited-original_pos,axis=-1)*100
        wrist = positions_edited[:,hand]*100
        deriv_wrist = np.diff(positions_edited[:,hand],n=3,axis=0)/metric.DT**3
        motion = trajectories[RIGHT].astype(np.float64)
        for idx in (*joints,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/scale[dims] if factor else motion[frames,dims]
        pose,d3 = physical(motion)
        pair.require(np.array_equal(deriv_wrist[seam],orig_d3[seam]) and np.array_equal(d3[seam],deriv[RIGHT][seam])
                     and torch.equal(pose[~pose_inner],matrices[RIGHT][~pose_inner]), 'Exact seam position, pose and D3')
        wrist_costs = {}
        for start,stop in ((40,50),(0,60)):
            span = f'{start}:{stop}'
            i,j = np.triu_indices(stop-start,1)
            distances = np.linalg.norm(wrist[start+i]-wrist[start+j],axis=1)
            wrist_costs[span] = {}
            for label,value,version in (('rms',float(np.sqrt(np.square(distances).mean())),935),
                                        ('peak',float(distances.max()),942)):
                anchor = anchors[version]['rows'][span]['right']
                refs = anchor['predictions_cm'] if label=='rms' else anchor['peaks_cm']
                intervals = [anchor['target_interval_cm']] if label=='rms' else anchor['target_intervals_cm']
                bounds = {k:[amplitude.error_difference_bounds(value,p,t) for t in intervals] for k,p in refs.items()}
                wrist_costs[span][label] = {k:[min(a for a,_ in b),max(bi for _,bi in b)] for k,b in bounds.items()}
        if factor:
            position = position_change(positions,wrist,pose_inner,published,np)
            angular_bounds = angular.extrema({**vectors,'edited':d3[inner].ravel()/np.sqrt(48*len(arm))},
                RIGHT,'edited',prefix,known,energy,prefix_cost,np)['interior_bounds_rad2_s6']
            world_bounds = world_d3.compare(deriv_wrist[inner],orig_d3[inner],radius,np)['bounds']
        else:
            position = angular_bounds = world_bounds = [0.,0.]
        relative = matrices[RIGHT].transpose(-1,-2)@pose
        distance = deps['rotation_log'](relative).norm(dim=-1).numpy()
        distance[torch.eq(matrices[RIGHT],pose).all(dim=-1).all(dim=-1).numpy()] = 0
        pose_bound = float(np.sqrt(np.square(distance).mean()))
        move = float(displacements[:,hand].max())
        rows[str(factor)] = dict(wrist_amplitude_error_changes_cm=wrist_costs, wrist_shift_cm=move,
            max_finger_shift_cm=float(displacements[:,finger_nodes].max()),
            max_local_pose_change_rad=float(distance.max()),
            right_arm_pose_full_rms_outer_rad=[-pose_bound,pose_bound],
            right_arm_pose_interior_rms_outer_rad=[-pose_bound*np.sqrt(60/57),pose_bound*np.sqrt(60/57)],
            wrist_position_interior_mse_bounds_cm2=position, wrist_position_full_mse_bounds_cm2=[x*57/60 for x in position],
            angular_interior_target_bounds_rad2_s6=angular_bounds, angular_full_target_bounds_rad2_s6=[x*48/57 for x in angular_bounds],
            wrist_interior_d3_target_bounds_m2_s6=world_bounds, wrist_full_d3_target_bounds_m2_s6=[x*48/57 for x in world_bounds],
            eligible=move<=.2+EPS and pose_bound<.001)
    one = rows['1']
    pair.require(np.allclose(one['angular_interior_target_bounds_rad2_s6'],anchors[955]['rows']['locked_vs_original']['interior_bounds_rad2_s6'],rtol=1e-10,atol=1e-8)
                 and np.allclose(one['wrist_interior_d3_target_bounds_m2_s6'],anchors[954]['wrist_interior_d3_error_change_bounds_m2_s6'],rtol=1e-10,atol=1e-8)
                 and np.allclose(one['wrist_position_interior_mse_bounds_cm2'],anchors[953]['rows']['interior']['mse_change_bounds_cm2'],rtol=1e-10,atol=1e-8),
                 'Factor one matches prior target bounds')
    # v956 also constrains target costs on the suffix. The direct product
    # distance used here is a looser but scale-independent pose certificate.
    prior_pose = anchors[956]['rows']['locked_vs_original']['regions']['full']['rms_change_bounds_rad'][1]
    pair.require(prior_pose <= one['right_arm_pose_full_rms_outer_rad'][1]+EPS < .001, 'Factor one pose cap')
    one_gain = one['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT][1]
    passed = [name for name,row in rows.items() if float(name)>1 and row['eligible'] and
              row['wrist_amplitude_error_changes_cm']['40:50']['rms'][RIGHT][1]<one_gain and
              row['wrist_amplitude_error_changes_cm']['40:50']['peak'][RIGHT][1]<=EPS and
              row['wrist_interior_d3_target_bounds_m2_s6'][1]<0]
    return dict(rows=rows, passing_factors=passed, hypothesis_supported=bool(passed), seams_exact=True,
                face_untouched=True,scope='One fixed-root diagnostic skeleton and case, four frames; held target constraints.')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v956 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(joint.read(FIRST/'STOP.json')['reason']=='Factor one matches prior target and pose bounds'
                 and not (FIRST/'result.json').exists(), 'Original parity STOP')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_locked_scale_screen.py'),
        first_attempt_stop=admission.digest(FIRST/'STOP.json'), first_attempt_claim=admission.digest(FIRST/'claim.json'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), factors=FACTORS, wrist_displacement_cap_cm=.2, full_pose_rms_cap_rad=.001,
        hypothesis='An eligible frozen factor above one improves next-window RMS amplitude more than factor one, with no worse peak, fixed seams and a certified interior world-wrist D3 gain.',
        controls='Scale frozen v950 increments on four frames and lock original world hand orientation; audit all five factors, flag out-of-cap factors and retain pose, position and angular target bounds.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {956:state}
        for version in range(955,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (935,936,942,950,953,954,955,956)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = state
        for _ in range(41):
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
        result = analyze(trajectories, stats, skeleton, anchors, published, metric, deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_LOCKED_SCALE_SCREEN', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
