"""Test one analytically determined step along the v1031 wrist arc."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_wrist_tangent_tradeoff as prior

pair, med, direct = prior.pair, prior.med, prior.direct
SOURCE = prior.OUT / 'final_state.json'
OUT = prior.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_d2_baseline_reach_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_BASELINE_REACH'
ARC_CAP = 50e-6
RMS_MARGIN = 1e-6
LIMIT = 45


def analyze(inputs, v973, previous, metric, deps):
    from scipy.optimize import brentq

    v1007, base, (mean, dev, std), skeleton, anchors, gate, refs, published, warm = inputs
    np, torch, fk, rotation = (deps[k] for k in ('np','torch','fk','Rotation'))
    frame = prior.FRAME
    arm = deps['groups'](deps['names'])[0]['right_arm']
    nodes = skeleton['joint_nodes']
    elbow, wrist = (nodes[j] for j in arm[-2:])
    left = nodes[deps['names'].index('LHand')]
    parent = skeleton['nodes'][elbow]['parent']

    def geometry(motion):
        return fk((motion[:,:141]*std+mean).reshape(60,47,3),skeleton)

    def diff(x,n):
        return np.diff(x,n=n,axis=0)/metric.DT**n

    masks = {n:{key:v.numpy() for key,v in deps['support']('cold_start',n)['masks'].items()}
             for n in (0,1,2,3)}
    _, bw, bp = geometry(base)
    _, _, rp = geometry(v973)
    radial = bp[frame,wrist]-bp[frame,elbow]
    length = np.linalg.norm(radial)
    axis = radial/length
    chord = np.asarray(previous['replay']['wrist_shift_m'])
    tangent = chord-axis*(axis@chord)
    direction = tangent/np.linalg.norm(tangent)

    def displacement(s):
        angle=s/length
        return direction*length*np.sin(angle)-2*radial*np.sin(angle/2)**2

    pair.require(np.max(np.abs(displacement(prior.STEP_M)-chord))<1e-12,'Verified v1031 arc')
    support=masks[2]['interior']
    pulse=np.zeros(60)
    pulse[frame]=1
    kernel=diff(pulse,2)[support]
    a=diff(bp[:,wrist],2)[support]
    r=diff(rp[:,wrist],2)[support]
    energy=lambda v:float(np.square(v).sum()/len(v))
    e0,er=energy(a),energy(r)
    g=2*kernel@a/len(kernel)
    q=float(kernel@kernel/len(kernel))
    threshold=(np.sqrt(er)-RMS_MARGIN)**2

    def energy_at(s):
        delta=displacement(s)
        return float(e0+g@delta+q*(delta@delta))

    cap_energy=energy_at(ARC_CAP)
    # On this arc, the squared chord is 2 L虏(1-cos(s/L)).
    B=length*(g@direction)
    C=2*q*length**2-g@radial
    derivative_upper=(B*np.cos(ARC_CAP/length)+max(0.,C)*np.sin(ARC_CAP/length))/length
    pair.require(B<0 and derivative_upper<0 and e0>threshold and ARC_CAP/length<np.pi/2,
                 'Strict monotonic descent and positive initial D2 gap')
    analytic=dict(base_energy=e0,v973_energy=er,threshold_energy=float(threshold),cap_energy=cap_energy,
                  quadratic=q,gradient=g.tolist(),derivative_upper=float(derivative_upper))
    if cap_energy>threshold:
        return dict(outcome='THRESHOLD_OUTSIDE_FROZEN_ARC',analytic=analytic,replay=None)
    step=brentq(lambda s:energy_at(s)-threshold,0,ARC_CAP,xtol=1e-15,maxiter=40)
    turn=rotation.from_rotvec(np.cross(axis,direction)*(step/length)).as_matrix()
    basis=fk.__globals__['C']
    edit=base.copy()
    def local_set(j, world_local):
        cols=slice(3*j,3*j+3)
        edit[frame,cols]=(rotation.from_matrix(basis.T@world_local@basis).as_rotvec()-mean[cols])/std[cols]
    local_set(arm[-2],bw[frame,parent].T@turn@bw[frame,elbow])
    _, temp, _=geometry(edit)
    local_set(arm[-1],temp[frame,elbow].T@bw[frame,wrist])
    _, ew, ep=geometry(edit)
    pair.require(np.array_equal(ep[:,[elbow,left]],bp[:,[elbow,left]]) and
                 np.array_equal(ep[np.arange(60)!=frame],bp[np.arange(60)!=frame]) and
                 np.array_equal(edit[:,141:],base[:,141:]) and np.max(np.abs(ew[:,wrist]-bw[:,wrist]))<1e-12 and
                 np.max(np.abs(ep[frame,wrist]-bp[frame,wrist]-displacement(step)))<1e-12,
                 'Exact controlled FK replay')
    pair.require(abs(energy(diff(ep[:,wrist],2)[support])-energy_at(step))<1e-10,'Exact D2 energy parity')
    descendants={wrist}
    for i,node in enumerate(skeleton['nodes']):
        if node['parent'] in descendants:
            descendants.add(i)
    fingers=sorted(descendants-{wrist})
    pair.require(len(fingers)==28,'Original distal support')
    selected=[elbow,wrist,*fingers]
    others={'v973':v973,'v1023':base,'v1007':v1007}
    positions={'v973':rp,'v1023':bp,'v1007':geometry(v1007)[2]}
    costs={}
    for key, pos in positions.items():
        metrics={}
        for n in (1,2,3):
            x,y=(diff(a[:,selected],n) for a in (pos,ep))
            m=masks[n]
            pair.require(np.array_equal(x[m['seam']],y[m['seam']]),'Exact Cartesian seams')
            u,v=(np.linalg.norm(z[m['interior']],axis=-1) for z in (x,y))
            change=np.sqrt(np.square(v).mean(0))-np.sqrt(np.square(u).mean(0))
            peak=v.max(0)-u.max(0)
            metrics[str(n)]=dict(elbow=float(change[0]),wrist=float(change[1]),
                                 distal_max=float(change[2:].max()),distal_increases=int((change[2:]>1e-9).sum()),
                                 peak_increases=int((peak>1e-9).sum()))
        costs[key]=metrics

    amp={}
    for lo,hi in ((40,50),(0,60)):
        i,j=np.triu_indices(hi-lo,1)
        values={k:float(np.sqrt(np.square((p[j+lo,wrist]-p[i+lo,wrist])*100).sum(1).mean()))
                for k,p in {**positions,'edit':ep}.items()}
        span=f'{lo}:{hi}'
        pair.require(min(values.values())>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                     'Same target amplitude regime')
        amp[span]={k:values['edit']-values[k] for k in positions}

    def physical(motion):
        mat,face=deps['physical'](torch.from_numpy(motion[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return mat[0][:,arm],deps['temporal'](mat,face,metric.DT)[0][2][0].numpy()[:,arm]

    mat, angular=physical(edit)
    original,_=physical(refs[3])
    def pose_delta(old):
        x=deps['rotation_log'](old.transpose(-1,-2)@mat).norm(dim=-1).numpy()
        x[torch.eq(old,mat).all(-1).all(-1).numpy()]=0
        return x
    x=pose_delta(original)
    pair.require(not x[:40].any() and not x[50:].any(),'Original shared pose supports')
    distance=np.sqrt(np.square(x).sum()/len(arm))
    packet=published['oracle_packet']
    wr=warm['right_history']
    pair.require(wr['target_sha256']==packet['target_sha256'],'Exact original pose target')
    full=60*wr['costs']['native173/component_mse/gesture_pose/full/right_arm']
    common=30*packet['segment_errors']['gesture_pose/first_0:30/right_arm']+max(
        10*wr['warm_pose']['right_arm'],3*wr['costs']['native173/component_mse/gesture_pose/seam/right_arm'])
    pose_bound=float((np.sqrt(full+2*np.sqrt(full-common+1e-12)*distance+distance**2)-np.sqrt(full))/np.sqrt(60)+1e-12)
    di,ds=(masks[3][k] for k in ('interior','seam'))
    radius=anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    d3_bounds,angle_bounds,position_bounds={},{},{}
    for key,motion in others.items():
        _,old=physical(motion)
        pair.require(np.array_equal(angular[ds],old[ds]),'Exact angular seams')
        a,b=(v[di].ravel()/np.sqrt(48*len(arm)) for v in (old,angular))
        center=float(b@b-a@a)
        half=float(2*np.sqrt(packet['self_motion']['gesture_jerk/interior/right_arm']['target_energy'])*np.linalg.norm(b-a))
        angle_bounds[key]=[center-half,center+half]
        d3_bounds[key]=prior.bound.compare(diff(ep[:,wrist],3)[di],diff(positions[key][:,wrist],3)[di],radius,np)['bounds']
        position_bounds[key]=float(np.linalg.norm((ep-positions[key])[masks[0]['interior'],wrist])*100/np.sqrt(57))
    vel=np.linalg.norm(diff(ep[40:50,wrist],1),axis=1)
    proxies={key:prior.proxy.relation(vel,np.linalg.norm(diff(val,1),axis=1),0,True,np)['coefficient']
             for key,val in dict(left=ep[40:50,left],face=edit[40:50,141:]).items()}
    hand_angle=float(pose_delta(physical(v973)[0])[frame,-1])
    retained=all(costs['v973'][str(n)]['distal_increases']==0 for n in (1,2,3))
    passed=(costs['v973']['2']['wrist']<0 and costs['v973']['3']['wrist']<0 and retained
            and all(row['v973']<0 for row in amp.values()) and pose_bound<=gate['pose_cap_rad'] and hand_angle<=.01)
    cols=[c for j in arm[-2:] for c in range(3*j,3*j+3)]
    return dict(outcome='D2_THRESHOLD_REACHED' if passed else 'FULL_COST_GATE_FAILED',analytic=analytic,
                replay=dict(arc_step_m=step,shift_m=displacement(step).tolist(),costs=costs,amplitude_delta_cm=amp,
                            pose_upper_rad=pose_bound,pose_cap_rad=gate['pose_cap_rad'],local_hand_delta_from_v973_rad=hand_angle,
                            wrist_d3_target_mse_bounds=d3_bounds,angular_target_mse_bounds=angle_bounds,
                            wrist_position_target_rms_halfwidth_cm=position_bounds,coordination_proxy=proxies,
                            normalized_edit=edit[frame,cols].tolist(),prediction_sha256=pair.array_hash(edit),
                            same_hand_orientation=True,face_exact=True,seams_exact=True))


def main():
    start=time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=prior.joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='One bounded step on the frozen v1031 arc reaches v973 wrist D2 while retaining v973 wrist amplitude, D3 and distal benefits and the original pose gate.',
        controls='Fixed v1023, v973 and v1007; fixed elbow, hand world orientation, other frames and expression.',
        arc_cap_m=ARC_CAP,d2_rms_margin_m_s2=RMS_MARGIN,max_fk_candidates=1,
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,root_iterations=40),
        stop='Preserve claim and STOP on binding, support, parity, geometry, RNG or time failure.',
        recovery='Use the existing claim and result or STOP without duplicate work.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch=deps['np'],deps['torch']
        rng=torch.get_rng_state()
        version=state
        for _ in range(7):
            version=med.bound_json(version['source_state'])
        inputs=direct.load(version,metric,deps)
        v973=np.load(pair.read_bound(state['sidecar_artifacts']['reference_float64.npy']),allow_pickle=False)
        result=analyze(inputs,v973,med.bound_json(state['result']),metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_D2_BASELINE_REACH',
            seconds=round(elapsed,3),actual_coordination='UNKNOWN',naturalness='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
