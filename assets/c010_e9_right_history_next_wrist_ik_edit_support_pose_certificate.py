"""Bound v999 pose cost using the exact editable support."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_fourfold_angular_d3_pose_budget as prior
from assets import c010_e9_right_history_world_wrist_seam_localization as world


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_equal_wrist_elbow_pose_tangent_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = '194784965ef690820515fc2b32336fd87d0f357d0067a50460a28e8883de2437'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_edit_support_pose_certificate_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_EDIT_SUPPORT_POSE_CERTIFICATE'
CAP = .001
GRID = 8192
ALLOWANCE = 1e-12
LIMIT = 45


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    original_motion = trajectories[RIGHT].astype(np.float64)
    original = (original_motion[:,:141]*std+mean).reshape(60,47,3)
    _,world_original,pos_original = fk(original,skeleton)
    original_hand = rotation.from_rotvec(original[frames,hand_id])
    current = rotation.from_rotvec(original[np.ix_(frames,ids)].reshape(-1,3))
    basis = fk.__globals__['C']

    def physical(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),
            mean_axis_angle=mean,std_axis_angle=stats[1],face_mean=np.zeros(51),face_std=np.ones(51))
        d3 = deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]
        return mat[0][:,arm],d3

    def replay(increments, correction=None):
        edited = original.copy()
        edited[np.ix_(frames,ids)] = (current*rotation.from_rotvec(increments.reshape(-1,3))).as_rotvec().reshape(4,2,3)
        if correction is None:
            local,turned,_ = fk(edited,skeleton)
            restore = turned[frames,hand].transpose(0,2,1)@world_original[frames,hand]
            edited[frames,hand_id] = rotation.from_matrix(local[frames,hand]@basis.T@restore@basis).as_rotvec()
        else:
            edited[frames,hand_id] = (original_hand*rotation.from_rotvec(correction)).as_rotvec()
        _,world_out,pos = fk(edited,skeleton)
        pair.require(np.allclose(world_out[:,hand],world_original[:,hand],rtol=0,atol=1e-12),
                     'Original world hand orientation')
        motion = original_motion.copy()
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return (*physical(motion),pos[:,hand],pair.array_hash(motion))

    def distance(a,b):
        delta = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return delta

    def rms(values):
        return float(np.sqrt(np.square(values).mean()))

    source = anchors[999]
    ik = source['ik']
    increments = np.asarray([ik['frames'][str(frame)]['arm_increments_rad'] for frame in frames])
    four_z = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    ref = {key:physical(trajectories[key])[0] for key in (BASE,OWN,RIGHT)}
    old_d3 = physical(original_motion)[1]
    four_mat,_,four_wrist,four_sha = replay(four_z)
    mat,angular,wrist,edited_sha = replay(increments,np.asarray(ik['hand_correction_rotvec_rad']))
    pair.require(edited_sha==source['edited_array_sha256'] and
                 four_sha==anchors[989]['fourfold_array_sha256'],'Exact saved normalized array identities')
    masks = {key:value.numpy() for key,value in deps['support']('cold_start',0)['masks'].items()}
    masks['suffix'] = masks['interior'] & (np.arange(60)>=30)
    pair.require([int(masks[k].sum()) for k in ('full','interior','seam','suffix')]==[60,57,3,27]
                 and len(arm)==4 and torch.equal(ref[BASE][:30],ref[OWN][:30]),'Original pose support')
    packet = published['oracle_packet']
    prefix = packet['segment_errors']['gesture_pose/first_0:30/right_arm']
    costs = {}
    for region in ('full','interior','seam'):
        field = f'component_mse/gesture_pose/{region}/right_arm'
        base = packet['native173'][field]
        costs[region] = {BASE:base,OWN:base+published['costs']['history_propagation']['native173/'+field]}
    for key in (BASE,OWN):
        pair.require(np.isclose(60*costs['full'][key],57*costs['interior'][key]+3*costs['seam'][key],
                                rtol=1e-12,atol=1e-10),'Published regional pose closure')
    costs['suffix'] = {key:(57*value-30*prefix)/27 for key,value in costs['interior'].items()}

    def target_bands(candidate):
        result = {}
        for region in ('full','interior','seam','suffix'):
            bands = []
            for key,value in costs[region].items():
                separation = rms(distance(candidate,ref[key])[masks[region]])
                target = np.sqrt(value)
                bands.append((abs(target-separation),target+separation))
            lo,hi = max(x[0] for x in bands),min(x[1] for x in bands)
            pair.require(0<=lo<=hi,'Nonempty target pose band')
            result[region] = [lo,hi]
        prefix_band = np.sqrt((27*np.square(result['suffix'])+30*prefix)/57)
        lo,hi = result['interior']
        result['interior'] = [max(lo,prefix_band[0]),min(hi,prefix_band[1])]
        return result

    def compare_pose(candidate, reference):
        delta = distance(candidate,reference)
        pair.require(not delta[~masks['suffix']].any(),'Exactly common prefix and seams')
        a,b = target_bands(reference),target_bands(candidate)
        step = rms(delta[masks['suffix']])
        cap = step*(a['suffix'][1]+b['suffix'][1])
        lower = max(b['suffix'][0]**2-a['suffix'][1]**2,-cap)
        upper = min(b['suffix'][1]**2-a['suffix'][0]**2,cap)
        pair.require(lower<=upper,'Ordered suffix MSE bounds')
        rows = {}
        for region,n in (('interior',57),('full',60)):
            mse = [lower*27/n,upper*27/n]
            den = [a[region][idx]+b[region][idx] for idx in (0,1)]
            pair.require(den[0]>0,'Positive pose RMS denominator')
            direct = step*np.sqrt(27/n)
            basic = [max(-direct,min(mse[0]/den[0],mse[0]/den[1])),
                     min(direct,max(mse[1]/den[0],mse[1]/den[1]))]
            # Both errors share the same unchanged prefix and, for full, seam energy.
            common = 30*prefix
            if region=='full':
                common += 3*max(a['seam'][0],b['seam'][0])**2
            def fraction(value):
                scaled = np.sqrt(27)*value
                return scaled/np.hypot(scaled,np.sqrt(common))
            # The RMS change on the full support is a contraction of the suffix RMS change.
            # Its scale is the secant slope of the corresponding square-root map.
            scale = np.sqrt(27/n)*max(fraction(a['suffix'][1]),fraction(b['suffix'][1]))
            tightened = [max(basic[0],-step*scale),min(basic[1],step*scale)]
            pair.require(tightened[0]<=tightened[1],'Ordered intersection')
            rows[region] = dict(mse_bounds_rad2=mse,original_method_rms_bounds_rad=basic,
                                rms_bounds_rad=tightened,shared_cost_lower_rad2_frames=common,
                                shared_cost_derivative_upper=scale)
        return rows

    old_pose = compare_pose(mat,ref[RIGHT])
    four_pose = compare_pose(mat,four_mat)
    direct_outer = rms(distance(mat,ref[RIGHT]))
    pair.require(np.allclose(old_pose['full']['original_method_rms_bounds_rad'],ik['pose']['full']['rms_bounds_rad'],
                            rtol=1e-10,atol=1e-11),'v999 original pose bound parity')
    d3_support = deps['support']('cold_start',3)['masks']
    inner,seam = (d3_support[key].numpy() for key in ('interior','seam'))
    w_old,w_four,w_new = (np.diff(value,n=3,axis=0)/metric.DT**3
                          for value in (pos_original[:,hand],four_wrist,wrist))
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    wrist_bound = world.compare(w_new[inner],w_four[inner],radius,np)['bounds']
    pair.require(np.array_equal(w_new[seam],w_old[seam]) and np.array_equal(angular[seam],old_d3[seam])
                 and np.allclose(wrist_bound,source['wrist_interior_d3_bounds_m2_s6'],rtol=1e-10,atol=1e-8),
                 'Frozen wrist D3 and angular seams')
    previous = anchors[1000]['combined_upper_rad']
    pair.require(abs(old_pose['full']['rms_bounds_rad'][1]+ALLOWANCE-previous)<1e-11,'v1000 shared-cost parity')
    pair.require(torch.equal(ref[RIGHT][:30],ref[BASE][:30]),'Exact published prefix for both predictions')
    delta = distance(mat,ref[RIGHT])
    changed = delta > 0
    pair.require(np.flatnonzero(changed.any(axis=1)).tolist()==frames,'Exact four-frame edit support')
    fixed_prefix_seam = old_pose['full']['shared_cost_lower_rad2_frames']

    def certified_upper(edit_mask):
        complement = masks['suffix'][:,None] & ~edit_mask
        pair.require(np.all(delta[~edit_mask]==0),'All pose changes contained in edit support')
        def norm(d,mask):
            return float(np.linalg.norm(d[mask])/np.sqrt(len(arm)))

        edit_distances, common_distances, scores_energy = [], [], []
        for name in (BASE,OWN):
            orig = distance(ref[RIGHT],ref[name])
            modified = distance(mat,ref[name])
            pair.require(np.array_equal(orig[complement],modified[complement]),'Common outside-support distances')
            edit_distances.append(max(norm(orig,edit_mask),norm(modified,edit_mask))+ALLOWANCE)
            common_distances.append(max(0.,norm(orig,complement)-ALLOWANCE))
            scores_energy.append(27*costs['suffix'][name]+ALLOWANCE)
        # c is the squared common-suffix error of the edited and unedited predictions.
        # For each reference, its common error norm is at least d_common - sqrt(c).
        # Keep a certified envelope by evaluating c at opposite ends of each grid cell.
        c_max = min((np.sqrt(e)+norm(distance(ref[RIGHT],ref[name]),complement))**2
                    for e,name in zip(scores_energy,(BASE,OWN)))+ALLOWANCE
        grid = np.linspace(0,c_max,GRID+1)
        c_lo,c_hi = grid[:-1],grid[1:]
        bands = []
        feasible = np.ones(GRID,dtype=bool)
        for e,u,v in zip(scores_energy,common_distances,edit_distances):
            q = e-np.maximum(0.,u-np.sqrt(c_hi))**2
            feasible &= q>=0
            bands.append(np.sqrt(np.maximum(0.,q))+v)
        max_edit = np.minimum(*bands)
        fraction = max_edit/np.hypot(max_edit,np.sqrt(c_lo+fixed_prefix_seam-ALLOWANCE))
        bound = norm(delta,edit_mask)/np.sqrt(60)*fraction
        pair.require(feasible.any() and np.isfinite(bound).all(),'Finite support relaxation')
        bound[~feasible] = -np.inf
        index = int(np.argmax(bound))
        return dict(upper_rad=float(bound[index])+ALLOWANCE, maximizing_common_cell_rad2_frames=grid[index:index+2].tolist(),
                    max_edit_l2_rad_frames=float(max_edit[index]), common_range_rad2_frames=[0,c_max],
                    reference_suffix_energy_rad2_frames=scores_energy, reference_common_distance=common_distances,
                    reference_edit_distance_upper=edit_distances, edit_slots=int(edit_mask.sum()),
                    shared_prefix_and_seam_floor_rad2_frames=fixed_prefix_seam, grids=GRID)

    four_frames = np.broadcast_to(np.isin(np.arange(60),frames)[:,None],delta.shape)
    frame_bound = certified_upper(four_frames)
    slot_bound = certified_upper(changed)
    final = min(previous,frame_bound['upper_rad'],slot_bound['upper_rad'])
    return dict(case='04000/1234', full_four_frame_bound=frame_bound, exact_joint_frame_bound=slot_bound,
                previous_upper_rad=previous,combined_upper_rad=final,margin_rad=CAP-final,
                upper_reduction_rad=previous-final,edited_array_sha256=edited_sha,
                wrist_d3_vs_four_m2_s6=wrist_bound,next_gain_cm=source['next_gain_cm'],full_gain_cm=source['full_gain_cm'],
                wrist_position_vs_four_cm2=source['position_interior_bounds_cm2'],
                angular_d3_vs_four_rad2_s6=source['angular_d3_interior_bounds_rad2_s6'],
                elbow_d3_interior_rms_delta_m_s3=source['proximal']['derivatives']['3']['interior']['nodes']['RArm1']['rms_delta'],
                worst_wrist_d3_delta_m_s3=source['worst_wrist_d3_delta_m_s3'],
                exact_seams=True,face_untouched=True,hypothesis_supported=bool(final<=CAP),
                actual_pose_direction='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1001 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_edit_support_pose_certificate.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=.001, optimization_steps=0, grid_intervals=GRID, outward_allowance=ALLOWANCE,
        hypothesis='The original 0.001 rad pose gate can be certified for the exact v999 trajectory using exact edited support and existing aggregate scores.',
        controls='Replay v999 without refitting. Compare the v1000 bound against a two-reference triangle bound on the four edited frames and actual changed joint-frame slots.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop'):
            pair.read_bound(state[key])
        score_state = joint.read(scores.SCORES)
        versions = {1001:state}
        for version in range(1000,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (936,950,989,999,1000)}
        published = med.bound_json(score_state['result'])['results']['04000']
        previous = versions[935]
        for _ in range(20):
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_EDIT_SUPPORT_POSE_CERTIFICATE', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
