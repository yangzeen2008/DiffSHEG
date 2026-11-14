"""Compare the two pose-certified predictions on the same frozen target."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_original_pose_gate as pose
from assets import c010_e9_right_history_next_wrist_ik_v1007_vs_v973_cost_audit as audit

pair, med, joint = audit.pair, audit.med, audit.joint
SOURCE = pose.OUT / 'final_state.json'
OUT = audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_DIRECT_V1007_COST'
LIMIT = 45
COUNTS = pose.half.COUNTS


def load(state, metric, deps):
    np = deps['np']
    versions = {1024: state}
    for version in range(1023, 934, -1):
        versions[version] = med.bound_json(versions[version+1]['source_state'])
    first, v1007, (mean, dev, std), skeleton, anchors, _ = pose.half.lock.base.load_inputs(versions[1016],metric,deps)
    candidate_record = med.bound_json(versions[1023]['result'])['replay']
    candidate = first.copy()
    forearm, hand = (deps['names'].index(name) for name in ('RArm1','RHand'))
    frame = pose.half.lock.FRAME
    candidate[frame,3*forearm:3*forearm+3] = v1007[frame,3*forearm:3*forearm+3]
    candidate[frame,3*hand:3*hand+3] = candidate_record['hand_normalized']
    gate = med.bound_json(state['result'])
    pair.require(gate['outcome']=='PASS' and gate['control_v1007']['target_rms_delta_outer_rad'][1]<=gate['pose_cap_rad'] and
                 pair.array_hash(candidate)==gate['candidate_sha256']==candidate_record['prediction_sha256'],
                 'Both frozen predictions passed the original pose cap')
    earlier = versions[935]
    for _ in range(20):
        earlier = med.bound_json(earlier['source_state'])
    evidence = med.bound_json(earlier['claim'])['evidence']
    history = {875:med.bound_json(evidence['history_tradeoff']['state'])}
    for version in range(874,832,-1):
        history[version] = med.bound_json(history[version+1]['source_state'])
    info = pair.admission()
    baseline, own, _ = audit.warm.prior.oracle.load_pair(info,pair.CASE,audit.joint.support.SOURCE,
        history[833]['new_capture_barrier'],med.current_run.factorial.OUT,history[837]['generation'],np)
    right = np.load(pair.read_bound(history[845]['right_history_capture']),allow_pickle=False)
    receipt = med.bound_json(history[845]['right_history_receipt'])
    warm_state = med.bound_json(state['warm_tail_public_score'])
    fixture = med.bound_json(med.bound_json(warm_state['source_state'])['result'])
    pair.require(pair.array_hash(right)==receipt['committed_sha256'] and fixture['anchor_sha256']==receipt['file_sha256'],
                 'Exact published right-history anchor')
    pair.require(pair.file_hash(audit.scores.SCORES)==audit.scores.SCORE_SHA,'Exact public score source')
    score_state = joint.read(audit.scores.SCORES)
    combined = np.concatenate((own[:30],baseline[30:]))
    saved = np.load(pair.read_bound(score_state['diagnostic_capture_bindings']['04000']),allow_pickle=False)
    pair.require(np.array_equal(saved,combined),'Exact published baseline capture')
    bprobe, oprobe = right.copy(),right.copy()
    bprobe[30:40], oprobe[30:40] = baseline[30:40],own[30:40]
    references = (combined,own,baseline,right,bprobe,oprobe)
    published = med.bound_json(score_state['result'])['results']['04000']
    warm_scores = med.bound_json(warm_state['result'])['scores']
    return v1007,candidate,(mean,dev,std),skeleton,anchors,gate,references,published,warm_scores


def evaluate(ref, edit, stats, skeleton, anchors, gate, references, published, warm_scores, metric, deps):
    from assets import c010_e9_right_history_world_wrist_seam_localization as wrist
    from assets import c010_e9_right_history_next_wrist_ik_pointwise_d3_witness_target_cost as position
    from assets import c010_e9_right_history_next_wrist_ik_locked_angular_target as angular
    from assets import c010_e9_right_history_next_wrist_ik_proximal_cost as proximal
    from assets import c010_e9_right_history_next_wrist_ik_distal_hand_rigidity as distal
    from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as coordination

    np,torch,fk = deps['np'],deps['torch'],deps['fk']
    mean,dev,std = stats
    hand = skeleton['joint_nodes'][deps['names'].index('RHand')]
    arm = list(deps['groups'](deps['names'])[0]['right_arm'])
    supports = {n:deps['support']('cold_start',n) for n in range(4)}
    pi = supports[0]['masks']['interior'].numpy()
    di,ds = (supports[3]['masks'][name].numpy() for name in ('interior','seam'))
    pair.require(pi.sum()==57 and di.sum()==48 and ds.sum()==9,'Original metric support')

    def geometry(motion):
        return fk((motion[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)[2]
    def pose_and_d3(motion):
        mat,face = deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return mat[0][:,arm],deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]

    tracks = [geometry(m)[:,hand] for m in (*references,ref,edit)]
    a,b = tracks[-2:]
    pair.require(np.array_equal(ref[:,141:],edit[:,141:]) and
                 np.flatnonzero(np.any(a!=b,axis=1)).tolist()==list(range(43,47)),'Frozen spatial and face support')
    old,new = (np.diff(track,n=3,axis=0)/metric.DT**3 for track in (a,b))
    pair.require(np.array_equal(old[ds],new[ds]),'Exact wrist D3 seams')
    radius = anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    wrist_d3 = wrist.compare(new[di],old[di],radius,np)
    pointwise = np.linalg.norm(new,axis=-1)-np.linalg.norm(old,axis=-1)

    packet = published['oracle_packet']
    scores = []
    closure = []
    for i in range(6):
        row = {}
        for region in ('full','interior','seam'):
            field = f'position_RMS_error_cm/{region}/RightHand'
            if i<3:
                score = packet['world_hand_errors'][field]
                if i==1:
                    score += published['costs']['history_propagation']['world_hand_errors/'+field]
                if i==2:
                    score -= published['costs']['fixed_history']['world_hand_errors/'+field]
            else:
                source = warm_scores[('right_history','baseline_history','own_history')[i-3]]
                pair.require(source['target_sha256']==packet['target_sha256'],'Exact common score target')
                score = source['costs']['world_hand_errors/'+field]
            row[region] = score**2
        residual = 60*row['full']-57*row['interior']-3*row['seam']
        pair.require(abs(residual)<1e-8,'All six position scores close on frozen support')
        closure.append(float(residual))
        scores.append(row['interior'])
    scaled = [track[pi].ravel()*100/np.sqrt(57) for track in tracks]
    position_mse = position.position_bounds(scaled[:6],scores,scaled[-2],scaled[-1],np)
    position_mse['score_closure'] = closure

    (old_pose,old_angle),(new_pose,new_angle) = [pose_and_d3(m) for m in (ref,edit)]
    pair.require(np.array_equal(old_angle[ds],new_angle[ds]),'Exact angular D3 seams')
    change = deps['rotation_log'](old_pose.transpose(-1,-2)@new_pose).norm(dim=-1).numpy()
    change[torch.eq(old_pose,new_pose).all(dim=-1).all(dim=-1).numpy()] = 0
    pose_distance = float(np.sqrt(np.square(change).mean()))
    caps = gate['control_v1007']['target_rms_delta_outer_rad'],gate['candidate']['target_rms_delta_outer_rad']
    pose_interval = [max(-pose_distance-1e-12,caps[1][0]-caps[0][1]),
                     min(pose_distance+1e-12,caps[1][1]-caps[0][0])]
    field = 'gesture_jerk/interior/right_arm'
    error = packet['native173']['component_mse/'+field]
    known = np.asarray([error,error+published['costs']['history_propagation']['native173/component_mse/'+field]])
    angular_vectors = {key:v[di].ravel()/np.sqrt(48*len(arm)) for key,v in (
        (audit.BASE,pose_and_d3(references[0])[1]),(audit.OWN,pose_and_d3(references[1])[1]),
        ('v1007',old_angle),('v1023',new_angle))}
    pair.require(np.isclose(angular_vectors[audit.BASE]@angular_vectors[audit.BASE],
        packet['self_motion'][field]['prediction_energy'],rtol=1e-12,atol=1e-8),'Angular score anchor')
    prefix = np.repeat(supports[3]['endpoints'].numpy()[di]<30,len(arm)*3)
    angle = angular.extrema(angular_vectors,'v1007','v1023',prefix,known,packet['self_motion'][field]['target_energy'],
        packet['segment_errors']['gesture_jerk/first_0:30/right_arm']*27/48,np)

    near = proximal.analyze(ref,edit,mean,std,skeleton,deps,metric.DT)
    far = distal.analyze(ref,edit,mean,std,skeleton,deps,metric.DT)
    proxy = coordination.compare(ref,edit,(mean,std),skeleton,deps,metric.DT)
    elbow = near['derivatives']['3']['interior']['nodes']['RArm1']
    positions = [geometry(m) for m in (ref,edit)]
    elbow_id = skeleton['joint_nodes'][deps['names'].index('RArm1')]
    d2mask = supports[2]['masks']['interior'].numpy()
    d2seam = supports[2]['masks']['seam'].numpy()
    nodes = {n['name']:i for i,n in enumerate(skeleton['nodes'])}
    distal_rows = far['derivatives']['3']['regions']['interior']['descendants']
    d2 = {}
    for name,index in [('elbow',elbow_id),('wrist',hand),*((k,nodes[k]) for k in distal_rows)]:
        xa,xb = (np.diff(p[:,index],n=2,axis=0)/metric.DT**2 for p in positions)
        pair.require(np.array_equal(xa[d2seam],xb[d2seam]),'Exact D2 seams')
        va,vb = (np.linalg.norm(x[d2mask],axis=1) for x in (xa,xb))
        d2[name] = dict(rms_delta=float(np.sqrt(np.square(vb).mean())-np.sqrt(np.square(va).mean())),
                        peak_delta=float(vb.max()-va.max()))
    amp = {}
    for lo,hi in ((40,50),(0,60)):
        i,j = np.triu_indices(hi-lo,1)
        x,y = [100*np.linalg.norm(track[j+lo]-track[i+lo],axis=1) for track in (a,b)]
        ra,rb = (float(np.sqrt(np.square(v).mean())) for v in (x,y))
        span = f'{lo}:{hi}'
        target = anchors[935]['rows'][span]['right']['target_interval_cm']
        pair.require(min(ra,rb)>target[1],'Both predictions exceed same amplitude target')
        amp[span] = dict(v1007_rms_cm=ra,v1023_rms_cm=rb,error_delta_cm=rb-ra,peak_delta_cm=float(y.max()-x.max()))
    bounds = dict(wrist_d3=wrist_d3['bounds'],wrist_position=position_mse['bounds'])
    wrist_cost = any(x[0]>0 for x in bounds.values())
    return dict(case='04000/1234',prediction_hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)},
        pose_gate_upper_rad={'v1007':caps[0][1],'v1023':caps[1][1]},pose_target_rms_delta_outer_rad=pose_interval,
        wrist_d3=wrist_d3,wrist_position=position_mse,angular_d3=angle,
        wrist_d3_pointwise_delta_m_s3=pointwise.tolist(),amplitude=amp,
        proximal=near,distal=far,d2=d2,coordination_proxy=proxy,
        hypothesis_supported=bool(elbow['rms_delta']<0 and sum(v['rms_delta']>1e-9 for v in distal_rows.values())<14 and wrist_cost),
        certified_wrist_target_regression=wrist_cost,fixed_face=True,fixed_seams=True,
        actual_coordination='UNKNOWN',actual_naturalness='UNKNOWN',actual_contact='UNKNOWN',
        exact_transfer='UNKNOWN',original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    start=time.monotonic()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=joint.read(SOURCE)
    pair.require(pair.file_hash(audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=audit.admission.digest(SOURCE),
        implementation=audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='The v1023 elbow D3 RMS improves, most descendants avoid a D3 RMS increase, and at least one wrist target error is certified worse than v1007.',
        controls='Exactly two pose-certified predictions, same target, 60 frames, 57 interior positions, 48 interior D3 endpoints.',
        quality_costs='Amplitude, world wrist position and D3, arm angular D3 and pose, elbow and distal D1-D3 including peaks, seams, face and lagged speed proxies.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,optimization_steps=0),
        stop='Preserve claim and STOP on binding, support, cost closure, RNG or time failure.',
        recovery='Use existing result or STOP; no duplicate run.',**COUNTS))
    try:
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        result=evaluate(*load(state,metric,deps),metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded local CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_DIRECT_V1007_COST',
            seconds=round(elapsed,3),**result,**COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
