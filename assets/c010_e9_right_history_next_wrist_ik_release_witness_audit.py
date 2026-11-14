"""Audit the frozen evidence and identify the minimum missing angular contrast."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_float64_sidecar_replay as prior
from assets import c010_e9_right_history_next_wrist_ik_locked_scale_screen as scale_screen
from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular_bounds
from assets import c010_e9_right_history_world_wrist_seam_localization as world


pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = prior.OUT / 'final_state.json'
SOURCE_SHA = '916332cc7d873649c8c631eb91bb432822eee93b3b7820dc4323bdfeafbce39d'
FIRST = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_release_witness_audit_LOCAL_20261113_v1'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_release_witness_audit_LOCAL_20261113_v2'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_RELEASE_WITNESS_AUDIT'
CAP = .001
WRIST_TOL = prior.WRIST_TOL
WORLD_ATOL = prior.WORLD_ATOL


def analyze(trajectories, stats, skeleton, anchors, published, metric, deps):
    np,torch,rotation,fk = deps['np'],deps['torch'],deps['Rotation'],deps['fk']
    names = deps['names']
    ids = [names.index(name) for name in JOINTS]
    hand_id = names.index('RHand')
    hand = skeleton['joint_nodes'][hand_id]
    arm = list(deps['groups'](names)[0]['right_arm'])
    frames = list(FRAMES)
    mean,std = stats[0],np.maximum(stats[1],.01)
    native = trajectories[RIGHT]
    pair.require(native.dtype.kind=='f' and native.dtype.itemsize<=8,'Floating capture storage')
    original_motion = native.astype(np.float64)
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

    def evaluate(increments, correction=None):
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
        return edited,pos

    def encode(increments, correction=None, storage_dtype=np.float64):
        edited,_ = evaluate(increments, correction)
        motion = native.astype(storage_dtype,copy=True)
        for idx in (*ids,hand_id):
            dims = slice(3*idx,3*(idx+1))
            motion[frames,dims] = (edited[frames,idx]-mean[dims])/std[dims]
        pair.require(np.array_equal(motion[:,141:],original_motion[:,141:]),'Fixed face')
        return motion

    def distance(a,b):
        delta = deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(dim=-1).all(dim=-1).numpy()] = 0.
        return delta

    def rms(values):
        return float(np.sqrt(np.square(values).mean()))

    four_z = 4*np.asarray([anchors[950]['frames'][str(frame)]['local_increment_rad'] for frame in frames])
    four_motion = encode(four_z)
    ref = {key:physical(trajectories[key])[0] for key in (BASE,OWN,RIGHT)}
    old_d3 = physical(original_motion)[1]
    four_mat,four_d3 = physical(four_motion)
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

    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][key].numpy() for key in ('interior','seam'))
    prefix_mask = np.repeat(support['endpoints'].numpy()[inner]<30,len(arm)*3)
    pair.require((int(inner.sum()),int(seam.sum()),int(prefix_mask.sum()))==(48,9,324),'Frozen D3 supports')
    field = 'gesture_jerk/interior/right_arm'
    base = packet['native173']['component_mse/'+field]
    known = np.asarray([base,base+published['costs']['history_propagation']['native173/component_mse/'+field]])
    energy = packet['self_motion'][field]['target_energy']
    prefix_cost = packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48
    normalize = np.sqrt(48*len(arm))
    vectors = {key:value[inner].ravel()/normalize for key,value in (
        (BASE,physical(trajectories[BASE])[1]),(OWN,physical(trajectories[OWN])[1]),
        ('four',four_d3),('original',old_d3))}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                            rtol=1e-12,atol=1e-8),'Frozen angular reference energy')

    def decode(motion):
        values = (motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
        _,orientation,position = fk(values,skeleton)
        return orientation[:,hand],position[:,hand]*100,values

    positions = {key:decode(motion)[1] for key,motion in trajectories.items()}
    wrist_old = positions[RIGHT]
    wrist_four = decode(four_motion)[1]

    def wrist_d3(wrist):
        return np.diff(wrist/100,n=3,axis=0)/metric.DT**3

    d_old,d_four = wrist_d3(wrist_old),wrist_d3(wrist_four)
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    active = np.zeros_like(native,dtype=bool)
    for idx in (*ids,hand_id):
        active[frames,3*idx:3*(idx+1)] = True
    center = anchors[967]['rows']['interior']
    refined = anchors[973]['row']
    center_z = np.asarray([center['ik']['frames'][str(frame)]['arm_increments_rad'] for frame in frames])
    center_motion = encode(center_z,np.asarray(center['ik']['hand_correction_rotvec_rad']))
    candidate_motion = encode(np.asarray(refined['joint_increments_rad']),
                              np.asarray(refined['hand_correction_rotvec_rad']))
    native_motion = candidate_motion.astype(native.dtype)
    pair.require(np.array_equal(center_motion[~active],native[~active]) and
                 np.array_equal(candidate_motion[~active],native[~active]) and
                 np.array_equal(native_motion[~active].view(np.uint8),native[~active].view(np.uint8)),
                 'Identical channels outside the 36 edits')
    candidate_d3 = physical(candidate_motion)[1]
    vector_rows = {**vectors,'inner':physical(center_motion)[1][inner].ravel()/normalize,
                   'v973':candidate_d3[inner].ravel()/normalize,
                   'native':physical(native_motion)[1][inner].ravel()/normalize}
    saved = anchors[977]
    native_controls = anchors[975]['rows']
    four = anchors[958]['rows']['4']
    baseline = four['v957_costs']
    comparable = dict(
        four=dict(amplitude_next_cm=0.,amplitude_full_cm=0.,wrist_d3_m2_s6=[0.,0.],
                  angular_d3_rad2_s6=[0.,0.],position_mse_cm2=[0.,0.],
                  pose_vs_original_rad=four['regions']['full']['rms_bounds_rad'],
                  pose_vs_four_rad=[0.,0.],max_wrist_displacement_cm=four['wrist_shift_cm'],
                  wrist_precision_pass=True,orientation_precision_pass=True,
                  representation_bytes=None),
    )
    for key,values,size in (
            ('inner',native_controls['v967']['float64'],None),
            ('v973',saved['rows']['sidecar'],saved['sparse_total_bytes']),
            ('native',saved['rows']['native'],saved['dense_float32_bytes'])):
        current = angular_bounds.extrema(vector_rows,'four',key,prefix_mask,known,energy,prefix_cost,np)
        pair.require(np.allclose(current['interior_bounds_rad2_s6'],values['angular_d3_rad2_s6']['four'],
                                 atol=1e-7,rtol=1e-10),f'Bound replay {key}')
        comparable[key] = dict(amplitude_next_cm=values['amplitude']['40:50']['vs_four_cm'],
            amplitude_full_cm=values['amplitude']['0:60']['vs_four_cm'],
            wrist_d3_m2_s6=values['wrist_d3_m2_s6']['four'],
            angular_d3_rad2_s6=current['interior_bounds_rad2_s6'],
            position_mse_cm2=values['position_mse_cm2']['four'],
            pose_vs_original_rad=values['pose_vs_original_rad'],
            pose_vs_four_rad=values['pose_vs_four_rad'],
            max_wrist_displacement_cm=values['max_wrist_displacement_cm'],
            wrist_precision_pass=values['wrist_precision_pass'],
            orientation_precision_pass=values['orientation_precision_pass'],
            representation_bytes=size)

    target_tests = {}
    endpoints = support['endpoints'].numpy()[inner]
    for reference in ('four','inner'):
        a,b = (vector_rows[key] for key in (reference,'v973'))
        change = b-a
        shift = float((a+b)@change)
        spread = angular_bounds.extrema(vector_rows,reference,'v973',prefix_mask,known,energy,prefix_cost,np)
        lo,hi = spread['interior_bounds_rad2_s6']
        active_rows = np.any(change.reshape(48,len(arm),3)!=0,axis=(1,2))
        support_endpoints = endpoints[active_rows].tolist()
        pair.require(support_endpoints==list(range(43,50)),'Exact seven affected derivative endpoints')
        projection = [(shift-hi)/2,(shift-lo)/2]
        target_tests[reference] = dict(bounds_rad2_s6=[lo,hi],prediction_energy_difference_rad2_s6=shift,
            target_projection_nonincrease_threshold_rad2_s6=shift/2,
            feasible_projection_interval_rad2_s6=projection,
            projection_shortfall_at_worst_rad2_s6=hi/2,extrema=spread['witnesses'],
            derivative_endpoints=support_endpoints,normalization_denominator=48*len(arm),
            sufficient_target_statistic='sum of target angular D3 times candidate-minus-reference D3 on the seven endpoints, divided by 48*4')
    angle = target_tests['four']['bounds_rad2_s6']
    center_angle = target_tests['inner']['bounds_rad2_s6']
    pair.require(saved['rows']['sidecar']==saved['rows']['float64'] and
                 comparable['v973']['wrist_d3_m2_s6'][1]<0 and comparable['v973']['pose_vs_original_rad'][1]<CAP
                 and angle[0]<0<angle[1],'Frozen release tradeoff')
    amplitude_gap = baseline['wrist_amplitude_error_changes_cm']['40:50']['rms'][BASE][1]+comparable['v973']['amplitude_next_cm']
    return dict(comparable=comparable,angular_identification=target_tests,full_baseline_amplitude_gap_cm=amplitude_gap,
                sidecar_incremental_bytes=saved['sparse_incremental_bytes'],
                sidecar_decode_overhead_ms=saved['decode_apply_median_ms']['sidecar']-saved['decode_apply_median_ms']['float64'],
                primary_open_metric='right arm interior angular D3 against fourfold',
                hypothesis_supported=True,eligible_for_expanded_claim=False)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v977 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    first_stop = FIRST / 'STOP.json'
    pair.require(pair.file_hash(first_stop) == 'e9458457c501e5dd5cbe6b595a1697acb3742115b3250b7e01faa48e9516046c',
                 'Preserve rejected sign assumption for v973 versus v967')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_release_witness_audit.py'),
        first_stop=admission.digest(first_stop), contract=state['contract'], case='04000/1234', frames=FRAMES, joints=(*JOINTS,'RHand'), window=(40,50), wrist_displacement_cap_cm=.2,
        full_pose_rms_cap_rad=CAP, max_joint_increment_rad=.02, wrist_residual_cap_cm=WRIST_TOL,
        reference_variants=(958,967,973,975,977), optimization_steps=0,
        hypothesis='The sparse replay retains the validated wrist and pose gates, while the observed angular D3 sign still depends on one shared-target projection.',
        controls='Use the bound v977 artifacts and v958/v967/v973/v975 records. Replay four frozen trajectories and calculate direct angular comparisons and the minimal sufficient target statistic.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {977:state}
        for version in range(976,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (936,950,958,967,973,975,977)}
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
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_RELEASE_WITNESS_AUDIT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
