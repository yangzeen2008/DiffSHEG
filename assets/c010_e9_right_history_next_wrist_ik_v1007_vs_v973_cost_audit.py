"""Compare frozen v1007 and v973 on the same target."""

import os
import time

from assets import c010_e9_right_history_next_wrist_ik_world_wrist_position_identification as prior

pair, med, joint, admission = prior.pair, prior.med, prior.joint, prior.admission
warm, scores = prior.warm, prior.scores
ROOT, CURRENT = prior.ROOT, prior.CURRENT
BASE, OWN, RIGHT = prior.BASE, prior.OWN, prior.RIGHT
FRAMES, JOINTS, LIMIT = prior.FRAMES, prior.JOINTS, prior.LIMIT
SOURCE = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_swing_position_d3_bound_LOCAL_20261113_v1/final_state.json'
SOURCE_SHA = 'db112fed0fa98d65ea59d4e392639e9b9ac301034bc0b1b08b541d9f1a36bbe7'
LIMIT = 45
WARM_STATE, WARM_SHA = prior.WARM_STATE, prior.WARM_SHA
OUT = ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_v1007_vs_v973_cost_audit_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_V1007_VS_V973_COST_AUDIT'


def analyze(trajectories, baseline, candidate, stats, anchors, published, metric, deps):
    from assets import c010_e9_right_history_world_wrist_seam_localization as wrist_d3
    from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
    from assets import c010_e9_right_history_next_wrist_ik_pointwise_d3_witness_target_cost as position
    from assets import c010_e9_right_history_next_wrist_ik_proximal_cost as proximal
    from assets import c010_e9_right_history_next_wrist_ik_distal_hand_rigidity as distal
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination

    np, torch, fk = deps['np'], deps['torch'], deps['fk']
    skeleton = anchors['skeleton']
    mean, dev = stats
    std = np.maximum(dev,.01)
    names = deps['names']
    ids = list(deps['groups'](names)[0]['right_arm'])
    hand = skeleton['joint_nodes'][names.index('RHand')]
    first = np.load(pair.read_bound(anchors['v973_binding']),allow_pickle=False)
    pair.require(pair.array_hash(first)==anchors[989]['candidate_array_sha256'] and
                 np.array_equal(first[:,141:],candidate[:,141:]),'Exact v973 and fixed expression')
    def pose(m):
        mat,face = deps['physical'](torch.from_numpy(m[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return mat[0][:,ids],deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,ids]

    def positions(m):
        return fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[2][:,hand]

    rp = [positions(m) for m in (first,candidate)]
    support = deps['support']('cold_start',3)
    inner,seam = (support['masks'][k].numpy() for k in ('interior','seam'))
    d = [np.diff(p,n=3,axis=0)/metric.DT**3 for p in rp]
    ms,cs = pose(first),pose(candidate)
    pair.require(np.array_equal(d[0][seam],d[1][seam]) and np.array_equal(ms[1][seam],cs[1][seam]),
                 'Exact common seam derivatives')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    world = wrist_d3.compare(d[1][inner],d[0][inner],radius,np)['bounds']
    packet = published['oracle_packet']
    field = 'gesture_jerk/interior/right_arm'
    error = packet['native173']['component_mse/'+field]
    known = np.asarray([error,error+published['costs']['history_propagation']['native173/component_mse/'+field]])
    prefix = np.repeat(support['endpoints'].numpy()[inner]<30,len(ids)*3)
    vectors = {k:v[inner].ravel()/np.sqrt(48*len(ids)) for k,v in (
        (BASE,pose(trajectories[BASE])[1]),(OWN,pose(trajectories[OWN])[1]),('v973',ms[1]),('v1007',cs[1]))}
    pair.require(np.isclose(vectors[BASE]@vectors[BASE],packet['self_motion'][field]['prediction_energy'],
                 rtol=1e-12,atol=1e-8),'Published angular anchor')
    angle = angular.extrema(vectors,'v973','v1007',prefix,known,packet['self_motion'][field]['target_energy'],
        packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48,np)['interior_bounds_rad2_s6']

    pi = deps['support']('cold_start',0)['masks']['interior'].numpy()
    pos_motions = [trajectories[BASE],trajectories[OWN],baseline,trajectories[RIGHT]]
    for m in (baseline,trajectories[OWN]):
        probe = trajectories[RIGHT].copy()
        probe[30:40] = m[30:40]
        pos_motions.append(probe)
    tracks = [positions(m)[pi].ravel()*100/np.sqrt(57) for m in pos_motions]
    key = 'position_RMS_error_cm/interior/RightHand'
    score = packet['world_hand_errors'][key]
    scores = [score,score+published['costs']['history_propagation']['world_hand_errors/'+key],
              score-published['costs']['fixed_history']['world_hand_errors/'+key]]
    for name in ('right_history','baseline_history','own_history'):
        row = anchors[861]['scores'][name]
        pair.require(row['target_sha256']==packet['target_sha256'],'Common score target')
        scores.append(row['costs']['world_hand_errors/'+key])
    pos = position.position_bounds(tracks,np.square(scores),rp[0][pi].ravel()*100/np.sqrt(57),
                                   rp[1][pi].ravel()*100/np.sqrt(57),np)

    geodesic = deps['rotation_log'](ms[0].transpose(-1,-2)@cs[0]).norm(dim=-1).numpy()
    geodesic[torch.eq(ms[0],cs[0]).all(dim=-1).all(dim=-1).numpy()] = 0
    pair.require(np.flatnonzero(np.any(geodesic>0,axis=1)).tolist()==list(FRAMES),'Fixed pose difference support')
    pose_distance = float(np.sqrt(np.square(geodesic).mean()))
    # Reverse triangle bounds the difference of RMS errors on the same target.
    pose_bound = [-pose_distance-1e-12,pose_distance+1e-12]
    amplitude = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = (v+lo for v in np.triu_indices(hi-lo,1))
        distances = [100*np.linalg.norm(p[j]-p[i],axis=1) for p in rp]
        amplitude[f'{lo}:{hi}'] = [float(np.sqrt(np.square(v).mean())) for v in distances]
    proximal_cost = proximal.analyze(first,candidate,mean,std,skeleton,deps,metric.DT)
    distal_cost = distal.analyze(first,candidate,mean,std,skeleton,deps,metric.DT)
    proxy = coordination.compare(first,candidate,(mean,std),skeleton,deps,metric.DT)
    # Absolute wrist norms are paired directly. Store each endpoint delta on the original support.
    absolute_d3 = np.linalg.norm(d[1],axis=1)-np.linalg.norm(d[0],axis=1)
    return dict(case='04000/1234', candidate_sha256=pair.array_hash(candidate),v973_sha256=pair.array_hash(first),
        amplitude_rms_cm=amplitude,wrist_d3_mse_delta_m2_s6=world,angular_d3_mse_delta_rad2_s6=angle,
        wrist_position_mse_delta_cm2=pos,pose_rms_delta_outer_rad=pose_bound,
        wrist_d3_local_delta_m_s3=absolute_d3[40:47].tolist(),
        proximal=proximal_cost,distal=distal_cost,coordination_proxy=proxy,
        hypothesis_supported=bool(world[1]<=0 and angle[1]<=0 and pos['bounds'][1]<=0 and pose_bound[1]<=0
            and all(v[1]<=v[0] for v in amplitude.values())),
        actual_pose_direction='UNKNOWN',actual_coordination='UNKNOWN',actual_contact='UNKNOWN')


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric

    pair.require(pair.file_hash(SOURCE) == SOURCE_SHA and pair.file_hash(scores.SCORES) == scores.SCORE_SHA,
                 'Frozen v1010 and v839')
    state = joint.read(SOURCE)
    pair.require(pair.file_hash(CURRENT) == state['current_sha256'] and state['next_single_unit'] == UNIT and
                 not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Live unit and no active model')
    pair.require(pair.file_hash(WARM_STATE)==WARM_SHA,'Frozen v861 published scores')
    OUT.mkdir(exist_ok=False)
    pair.save(OUT/'claim.json', dict(unit=UNIT, source=admission.digest(SOURCE), scores=admission.digest(scores.SCORES),
        implementation=admission.digest(ROOT/'assets/c010_e9_right_history_next_wrist_ik_v1007_vs_v973_cost_audit.py'),
        contract=state['contract'], case='04000/1234', frames=FRAMES, extra_references=('v861 right history','v861 baseline window','v861 own window'), warm_scores=admission.digest(WARM_STATE),
        hypothesis='Frozen v1007 is no worse than v973 across measured amplitude and same-target certified pose, wrist, and angular D3 errors.',
        controls='Compare the exact two published arrays directly with a shared wrist D3 norm ball, shared angular target energy and scores, six position distances, and geometry and coordination proxies.',
        limit_seconds=LIMIT, cpu_threads=1, full_model_calls=0, training_steps=0, label_reads=0, transfer_bytes=0,
        stop='Binding, support, analytic bound or witness verification or time failure. Retain claim and STOP.'))
    try:
        for key in (*admission.INHERITED, 'feedback_attention_first_stop', 'centroid_preflight_stop',
                    'centroid_serialization_stop', 'wrist_amplitude_first_attempt_stop', 'boundary_fixed_lengths_first_attempt_stop', 'ik_angular_first_attempt_stop','ik_scale_first_attempt_stop', 'ik_scaled_witness_first_attempt_stop', 'ik_fixed_blend_first_attempt_stop', 'ik_fourfold_envelope_first_attempt_stop','ik_angular_pose_bound_first_attempt_stop','native_ulp_first_attempt_stop','native_ulp_second_attempt_stop','release_witness_first_attempt_stop'):
            pair.read_bound(state[key])
        for binding in state['sidecar_artifacts'].values():
            pair.read_bound(binding)
        score_state = joint.read(scores.SCORES)
        versions = {1010:state}
        for version in range(1009,934,-1):
            versions[version] = med.bound_json(versions[version+1]['source_state'])
        anchors = {v:med.bound_json(versions[v]['result']) for v in (936,989,1007)}
        anchors['v973_binding'] = state['sidecar_artifacts']['reference_float64.npy']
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
        anchors['skeleton'] = metric._source(med.bound_json(info['proposed_contract']['source_binding']), deps['names'], np)
        candidate = right.astype(np.float64)
        raw = np.asarray(anchors[1007]['physical_axis_angle_updates_rad'])
        pair.require(raw.shape==(4,3,3) and np.isfinite(raw).all(),'Frozen saved joint updates')
        mean,std = stats[0],np.maximum(stats[1],.01)
        for k,name in enumerate((*JOINTS,'RHand')):
            idx = deps['names'].index(name)
            dims = slice(3*idx,3*(idx+1))
            candidate[list(FRAMES),dims] = (raw[:,k]-mean[dims])/std[dims]
        pair.require(pair.array_hash(candidate)==anchors[1007]['edited_array_sha256'],'Exact v1007 replay')
        warm_state = joint.read(WARM_STATE)
        warm_fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
        pair.require(warm_fixture['anchor_sha256']==receipt['file_sha256'],'v861 anchor file identity')
        anchors[861] = med.bound_json(warm_state['result'])
        result = analyze(trajectories,base,candidate,stats,anchors,published,metric,deps)
        elapsed = time.monotonic()-start
        pair.require(elapsed <= LIMIT and not torch.cuda.is_initialized() and torch.equal(rng, torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json', dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_V1007_VS_V973_COST_AUDIT', **result,
            seconds=round(elapsed, 3), captures=3, quality_rows=0, full_model_calls=0, training_steps=0,
            label_reads=0, transfer_bytes=0))
    except Exception as exc:
        pair.save(OUT/'STOP.json', dict(reason=str(exc), seconds=round(time.monotonic()-start, 3), retry=False))
        raise


if __name__ == '__main__':
    main()
