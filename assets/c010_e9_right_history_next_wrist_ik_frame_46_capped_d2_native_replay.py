"""Replay the fixed v1032 edit with matched float32 storage and float64 metrics."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_d2_baseline_reach as reach

direct, pair, med = reach.direct, reach.pair, reach.med
SOURCE = reach.OUT/'final_state.json'
OUT = direct.audit.ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_d2_native_replay_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_NATIVE_REPLAY'
LIMIT = 45
ORIENTATION_TOL = 1e-6


def analyze(inputs, v973, frozen, metric, deps):
    ref, base, (mean, dev, std), skeleton, anchors, _, refs, published, warm = inputs
    np, torch, fk = (deps[k] for k in ('np','torch','fk'))
    arm = list(deps['groups'](deps['names'])[0]['right_arm'])
    nodes = skeleton['joint_nodes']
    elbow,wrist = (nodes[j] for j in arm[-2:])
    left = nodes[deps['names'].index('LHand')]
    frame = reach.prior.FRAME
    cols = [3*j+k for j in arm[-2:] for k in range(3)]
    edit = base.copy()
    edit[frame,cols] = frozen['normalized_edit']
    pair.require(pair.array_hash(edit)==frozen['prediction_sha256'],'Exact frozen edit')
    mask = np.ones(edit.shape,dtype=bool)
    mask[frame,cols] = False
    pair.require(np.array_equal(edit[mask],base[mask]),'Exact six-channel difference support')
    rounded_edit = edit.copy()
    rounded_edit[frame,cols] = edit[frame,cols].astype(np.float32)
    exact = dict(v973=v973,v1007=ref,v1023=base,v1032=edit)
    native = {k:m.astype(np.float32).astype(np.float64) for k,m in exact.items()}
    modes = dict(float64=exact,six_channels={**exact,'v1032':rounded_edit},float32=native)
    pair.require(np.array_equal(refs[3],refs[3].astype(np.float32)),'Original history is already native')
    descendants = {wrist}
    for i,node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(i)
    fingers=sorted(descendants-{wrist})
    selected=[elbow,wrist,*fingers]
    supports={n:{k:v.numpy() for k,v in deps['support']('cold_start',n)['masks'].items()} for n in (0,1,2,3)}
    pair.require([int(supports[n]['interior'].sum()) for n in range(4)]==[57,56,52,48] and len(fingers)==28,
                 'Exact Cartesian support')

    def diff(x,n):
        return np.diff(x,n=n,axis=0)/metric.DT**n

    def physical(m):
        mat,face=deps['physical'](torch.from_numpy(m[None].astype(np.float64)),mean_axis_angle=mean,
                    std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return mat[0][:,arm],deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]

    def angle(a,b):
        delta=deps['rotation_log'](a.transpose(-1,-2)@b).norm(dim=-1).numpy()
        delta[torch.eq(a,b).all(-1).all(-1).numpy()]=0
        return delta

    original,_=physical(refs[3])
    packet=published['oracle_packet']
    score=warm['right_history']
    pair.require(score['target_sha256']==packet['target_sha256'],'Same target pose')
    pose_energy=60*score['costs']['native173/component_mse/gesture_pose/full/right_arm']
    common=30*packet['segment_errors']['gesture_pose/first_0:30/right_arm']+max(
        10*score['warm_pose']['right_arm'],3*score['costs']['native173/component_mse/gesture_pose/seam/right_arm'])
    pair.require(0<common<pose_energy,'Valid common pose energy')
    d3_radius=anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    angular_radius=np.sqrt(packet['self_motion']['gesture_jerk/interior/right_arm']['target_energy'])
    outcomes={}

    def data(motion):
        raw=(motion[:,:141]*std+mean).reshape(60,47,3)
        _,world,position=fk(raw,skeleton)
        local,angular=physical(motion)
        return world,position,local,angular

    for label,motions in modes.items():
        all_data={k:data(m) for k,m in motions.items()}
        world,position,local,angular=all_data['v1032']
        orig_delta=angle(original,local)
        pair.require(not orig_delta[:40].any() and not orig_delta[50:].any(),'Exact pose energy support')
        dist=float(np.linalg.norm(orig_delta)/np.sqrt(len(arm)))
        pose_hi=float((np.sqrt(pose_energy+2*np.sqrt(pose_energy-common+1e-12)*dist+dist**2)-
                       np.sqrt(pose_energy))/np.sqrt(60)+1e-12)
        hand_delta=float(angle(all_data['v973'][2],local)[frame,-1])
        hand_drift=float(np.max(np.abs(world[:,wrist]-all_data['v1023'][0][:,wrist])))
        costs={}
        for key,(old_world,old_pos,old_local,old_ang) in all_data.items():
            if key=='v1032':
                continue
            pair.require(np.array_equal(motions[key][:,141:],motions['v1032'][:,141:]) and
                         np.array_equal(old_pos[:,left],position[:,left]),'Exact matched face and left wrist')
            cart={}
            for n in (1,2,3):
                i,s=(supports[n][k] for k in ('interior','seam'))
                a,b=(diff(x[:,selected],n) for x in (old_pos,position))
                pair.require(np.array_equal(a[s],b[s]),'Exact matched Cartesian seams')
                u,v=(np.linalg.norm(z[i],axis=-1) for z in (a,b))
                rms0,rms1=(np.sqrt(np.square(z).mean(0)) for z in (u,v))
                delta=rms1-rms0
                peak=v.max(0)-u.max(0)
                cart[str(n)]=dict(wrist=float(delta[1]),old_wrist=float(rms0[1]),new_wrist=float(rms1[1]),
                    elbow=float(delta[0]),descendant_increases=int((delta[2:]>1e-9).sum()),
                    worst_descendant=float(delta[2:].max()),peak_increases=int((peak>1e-9).sum()),
                    rms_deltas=delta.tolist(),peak_deltas=peak.tolist())
            amp={}
            for lo,hi in ((40,50),(0,60)):
                x,y=np.triu_indices(hi-lo,1)
                vals=[float(np.sqrt(np.square(pos[y+lo,wrist]-pos[x+lo,wrist]).sum(1).mean())*100)
                      for pos in (old_pos,position)]
                span=f'{lo}:{hi}'
                pair.require(min(vals)>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                             'Same amplitude error sign')
                amp[span]=vals[1]-vals[0]
            i,s=(supports[3][k] for k in ('interior','seam'))
            pair.require(np.array_equal(old_ang[s],angular[s]),'Exact angular D3 seams')
            a,b=(z[i].ravel()/np.sqrt(48*len(arm)) for z in (old_ang,angular))
            c=float(b@b-a@a)
            h=float(2*angular_radius*np.linalg.norm(b-a))
            m=supports[0]['interior']
            position_bound=float(np.linalg.norm((position-old_pos)[m,wrist])*100/np.sqrt(57))
            wrist_d3=reach.prior.bound.compare(diff(position[:,wrist],3)[i],diff(old_pos[:,wrist],3)[i],d3_radius,np)['bounds']
            costs[key]=dict(cartesian=cart,amplitude_error_delta_cm=amp,position_target_rms_halfwidth_cm=position_bound,
                            wrist_d3_target_mse_bounds=wrist_d3,angular_target_mse_bounds=[c-h,c+h])
        speed=np.linalg.norm(diff(position[40:50,wrist],1),axis=1)
        partners=dict(left=position[40:50,left],face=motions['v1032'][40:50,141:])
        proxies={k:reach.prior.proxy.relation(speed,np.linalg.norm(diff(x,1),axis=1),0,True,np)['coefficient']
                 for k,x in partners.items()}
        outcomes[label]=dict(costs=costs,pose_upper_rad=pose_hi,hand_angle_rad=hand_delta,
            max_hand_orientation_matrix_residual=hand_drift,coordination_proxy=proxies)

    changes={}
    for key in ('v973','v1007','v1023'):
        rows=[outcomes[label]['costs'][key]['cartesian']['2'] for label in modes]
        a,b,c=rows
        edit_effect=b['new_wrist']-a['new_wrist']
        matched_storage=c['wrist']-b['wrist']
        pair.require(abs(c['wrist']-a['wrist']-edit_effect-matched_storage)<1e-12,'D2 rounding decomposition')
        changes[key]=dict(edit_channels_rms_effect=edit_effect,rest_of_candidate_rms_effect=c['new_wrist']-b['new_wrist'],
            matched_reference_rms_effect=c['old_wrist']-a['old_wrist'],paired_remainder_effect=matched_storage,
            total_paired_effect=c['wrist']-a['wrist'])
    for key,x in frozen['costs'].items():
        a=outcomes['float64']['costs'][key]['cartesian']
        pair.require(all(abs(a[n]['wrist']-x[n]['wrist'])<1e-10 and abs(a[n]['elbow']-x[n]['elbow'])<1e-10 for n in ('1','2','3')),
                     'Exact v1032 metric parity')
    f32=outcomes['float32']
    v=f32['costs']['v973']
    passed=(v['cartesian']['2']['wrist']<0 and v['cartesian']['3']['wrist']<0 and
            all(x<0 for x in v['amplitude_error_delta_cm'].values()) and
            all(r['descendant_increases']==0 for r in v['cartesian'].values()) and
            f32['pose_upper_rad']<.001 and f32['hand_angle_rad']<.01 and
            f32['max_hand_orientation_matrix_residual']<ORIENTATION_TOL)
    return dict(outcome='NATIVE_MARGIN_RETAINED' if passed else 'NATIVE_COST_GATE_FAILED',
                modes=outcomes,d2_rounding_decomposition=changes,fixed_face=True,fixed_seams=True,
                native_array_hashes={k:pair.array_hash(v.astype(np.float32)) for k,v in native.items()},
                actual_coordination='UNKNOWN',actual_naturalness='UNKNOWN',contact='UNKNOWN',
                original_neural_final_rng_flags='UNKNOWN_PRESERVED')


def main():
    start=time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=reach.prior.joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='Matched full float32 storage retains the v973 wrist D2 threshold and other v1032 gates.',
        controls='Frozen v1032, v1023, v973 and v1007; float64 exact, only six edited channels rounded, or all normalized values rounded.',
        quality='Same float64 FK and metrics after storage, 60 frames and original supports, exact face and seam controls.',
        orientation_matrix_tolerance=ORIENTATION_TOL,resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,new_candidates=0),
        stop='Preserve claim and STOP on binding, support, parity, finite, RNG or time failure.',
        recovery='Resume from existing claim and result or STOP.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch=(deps[k] for k in ('np','torch'))
        rng=torch.get_rng_state()
        version=state
        for _ in range(8):
            version=med.bound_json(version['source_state'])
        inputs=direct.load(version,metric,deps)
        v973=np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']),allow_pickle=False)
        frozen=med.bound_json(state['result'])['replay']
        result=analyze(inputs,v973,frozen,metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_NATIVE_REPLAY',
            seconds=round(elapsed,3),**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
