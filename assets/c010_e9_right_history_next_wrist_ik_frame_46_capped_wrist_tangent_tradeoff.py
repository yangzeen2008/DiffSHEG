"""Test common wrist descent on the fixed-elbow reachable sphere."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct
from assets import c010_e9_right_history_world_wrist_seam_localization as bound
from assets import c010_e9_right_history_next_wrist_ik_coordination_proxy_sensitivity as proxy

pair, med, joint = direct.pair, direct.med, direct.joint
ROOT = direct.audit.ROOT
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_position_positive_certificate_LOCAL_20261113_v1/final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_wrist_tangent_tradeoff_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_WRIST_TANGENT_TRADEOFF'
FRAME = 46
STEP_M = 1e-6
LIMIT = 45
TOL = 1e-10


def analyze(older, base, stats, skeleton, anchors, gate, refs, published, warm, metric, deps):
    from scipy.optimize import linprog

    np, torch, fk, rotation = (deps[k] for k in ('np','torch','fk','Rotation'))
    mean, dev, std = stats
    arm = list(deps['groups'](deps['names'])[0]['right_arm'])
    nodes = skeleton['joint_nodes']
    elbow, hand = (nodes[j] for j in arm[-2:])
    left = nodes[deps['names'].index('LHand')]
    parent = skeleton['nodes'][elbow]['parent']
    finger_nodes = {hand}
    for i,node in enumerate(skeleton['nodes']):
        if node['parent'] in finger_nodes:
            finger_nodes.add(i)
    fingers = sorted(finger_nodes-{hand})
    pair.require(len(fingers)==28,'Original distal support')
    supports = {k:deps['support']('cold_start',k)['masks'] for k in (0,1,2,3)}
    masks = {k:{name:v.numpy() for name,v in rows.items()} for k,rows in supports.items()}
    pair.require([int(masks[k]['interior'].sum()) for k in (0,1,2,3)]==[57,56,52,48],'Original supports')

    def geometry(m):
        return fk((m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3),skeleton)

    def diff(x,k):
        return np.diff(x,n=k,axis=0)/metric.DT**k

    _, bw, bp = geometry(base)
    radial = bp[FRAME,hand]-bp[FRAME,elbow]
    length = float(np.linalg.norm(radial))
    axis = radial/length
    x = np.eye(3)[np.argmin(np.abs(axis))]
    x -= axis*(x@axis)
    x /= np.linalg.norm(x)
    tangent = np.stack((x,np.cross(axis,x)),axis=1)
    pair.require(np.max(np.abs(tangent.T@axis))<1e-12,'Tangent is orthogonal to the forearm')
    track = bp[:,hand]
    pulse = np.zeros(60)
    pulse[FRAME]=1
    gradients = {}
    for lo,hi in ((40,50),(0,60)):
        gradients[f'amplitude_{lo}_{hi}'] = 4*(track[FRAME]-track[lo:hi].mean(axis=0))/(hi-lo-1)
    for k in (2,3):
        sel=masks[k]['interior']
        gradients[f'd{k}']=2*diff(pulse,k)[sel]@diff(track,k)[sel]/sel.sum()
    projected = {name:tangent.T@g for name,g in gradients.items()}
    primary=('amplitude_40_50','d2','d3')
    G=np.stack([projected[k]/np.linalg.norm(projected[k]) for k in primary])
    fit=linprog([0.,0.,-1.],A_ub=np.c_[G,np.ones(3)],b_ub=np.zeros(3),
        bounds=[(-1,1),(-1,1),(None,None)],method='highs',options=dict(maxiter=50,time_limit=3.0))
    pair.require(fit.success and np.isfinite(fit.x).all(),'Finite bounded tangent optimization')
    w=-fit.ineqlin.marginals
    pair.require(min(w)>=-1e-12 and abs(w.sum()-1)<1e-10,'Dual weights')
    out=dict(projected_gradients={k:v.tolist() for k,v in projected.items()},normalized_gradients=G.tolist(),
             primary=list(primary),tangent_basis=tangent.tolist(),box_margin=float(fit.x[2]),
             dual_weights=w.tolist(),dual_upper=float(np.linalg.norm(w@G,ord=1)),replay=None)
    if fit.x[2]<=TOL:
        out['outcome']='NO_STRICT_DIRECTION' if out['dual_upper']<=TOL else 'UNKNOWN'
        return out

    direction=tangent@(fit.x[:2]/np.linalg.norm(fit.x[:2]))
    turn=rotation.from_rotvec(np.cross(axis,direction)*(STEP_M/length)).as_matrix()
    edit=base.copy()
    def set_local(j,world_matrix):
        cols=slice(3*j,3*j+3)
        local=fk.__globals__['C'].T@world_matrix@fk.__globals__['C']
        edit[FRAME,cols]=(rotation.from_matrix(local).as_rotvec()-mean[cols])/std[cols]
    set_local(arm[-2],bw[FRAME,parent].T@turn@bw[FRAME,elbow])
    _, temp, _=geometry(edit)
    set_local(arm[-1],temp[FRAME,elbow].T@bw[FRAME,hand])
    _, ew, ep=geometry(edit)
    shift=ep[FRAME,hand]-bp[FRAME,hand]
    pair.require(np.array_equal(ep[:,[elbow,left]],bp[:,[elbow,left]]) and
                 np.array_equal(edit[:,141:],base[:,141:]) and np.array_equal(ep[np.arange(60)!=FRAME],bp[np.arange(60)!=FRAME]) and
                 np.max(np.abs(ew[:,hand]-bw[:,hand]))<1e-12 and
                 np.max(np.abs(shift-(turn@radial-radial)))<1e-12,'Exact constrained FK replay')
    p0,p1,ph,pr=(geometry(m)[2] for m in (older,base,edit,refs[3]))
    compare=dict(v1023=p1,v1007=p0,unedited=pr)
    costs={}
    for key,pts in compare.items():
        rows={}
        for k in (1,2,3):
            a,b=(diff(p[:,[elbow,hand,*fingers]],k) for p in (pts,ph))
            sel=masks[k]['interior']
            pair.require(np.array_equal(a[masks[k]['seam']],b[masks[k]['seam']]),'Exact Cartesian seams')
            u,v=(np.linalg.norm(x[sel],axis=-1) for x in (a,b))
            delta=np.sqrt(np.square(v).mean(0))-np.sqrt(np.square(u).mean(0))
            peaks=v.max(0)-u.max(0)
            rows[str(k)]=dict(elbow=float(delta[0]),wrist=float(delta[1]),distal_increases=int((delta[2:]>1e-9).sum()),
                distal_max=float(delta[2:].max()),peak_increases=int((peaks>1e-9).sum()),rms_delta=delta.tolist())
        costs[key]=rows
    baseline_audit={}
    amp={}
    for lo,hi in ((40,50),(0,60)):
        i,j=np.triu_indices(hi-lo,1)
        span=f'{lo}:{hi}'
        values={key:float(np.sqrt(np.square((p[j+lo,hand]-p[i+lo,hand])*100).sum(1).mean()))
                for key,p in {**compare,'new':ph}.items()}
        pair.require(min(values.values())>anchors[935]['rows'][span]['right']['target_interval_cm'][1],
                     'Same amplitude error sign')
        amp[span]={key:values['new']-values[key] for key in compare}
        baseline_audit[f'amplitude_{lo}_{hi}']=(values['new']**2-values['v1023']**2)/10000
    for k in (2,3):
        sel=masks[k]['interior']
        baseline_audit[f'd{k}']=float((np.square(diff(ph[:,hand],k)[sel])-np.square(diff(p1[:,hand],k)[sel])).sum()/sel.sum())
    pair.require(all(baseline_audit[key]<0 for key in primary),'Finite step confirms all three primary directions')
    upper=anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0][1]*np.sqrt(48)
    di=masks[3]['interior']
    wrist_bounds={key:bound.compare(diff(ph[:,hand],3)[di],diff(p[:,hand],3)[di],upper,np)['bounds']
                  for key,p in compare.items()}
    position_outer={key:float(np.linalg.norm((ph-p)[masks[0]['interior'],hand])*100/np.sqrt(57))
                    for key,p in compare.items()}
    face=edit[40:50,141:]
    right_speed=np.linalg.norm(diff(ph[40:50,hand],1),axis=1)
    coord={key:proxy.relation(right_speed,np.linalg.norm(diff(v,1),axis=1),0,True,np)['coefficient']
           for key,v in dict(left=ph[40:50,left],face=face).items()}

    def physical(m):
        mat,expr=deps['physical'](torch.from_numpy(m[None].astype(np.float64)),mean_axis_angle=mean,
            std_axis_angle=dev,face_mean=np.zeros(51),face_std=np.ones(51))
        return mat[0][:,arm],deps['temporal'](mat,expr,metric.DT)[0][2][0].numpy()[:,arm]

    mat, angular=physical(edit)
    base_mat,base_angular=physical(base)
    original_mat,_=physical(refs[3])
    def geodesic(other):
        delta=deps['rotation_log'](other.transpose(-1,-2)@mat).norm(dim=-1).numpy()
        delta[torch.eq(other,mat).all(-1).all(-1).numpy()]=0
        return delta
    orig=geodesic(original_mat)
    distance=float(np.sqrt(np.square(orig).sum()/len(arm)))
    packet=published['oracle_packet']
    wr=warm['right_history']
    pair.require(wr['target_sha256']==packet['target_sha256'],'Same published pose target')
    total=60*wr['costs']['native173/component_mse/gesture_pose/full/right_arm']
    common=30*packet['segment_errors']['gesture_pose/first_0:30/right_arm']+max(
        10*wr['warm_pose']['right_arm'],3*wr['costs']['native173/component_mse/gesture_pose/seam/right_arm'])
    pair.require(not orig[:40].any() and not orig[50:].any() and 0<common<total,'Original pose unchanged common supports')
    pose_upper=float((np.sqrt(total+2*np.sqrt(total-common+1e-12)*distance+distance**2)-np.sqrt(total))/np.sqrt(60)+1e-12)
    pair.require(np.array_equal(angular[masks[3]['seam']],base_angular[masks[3]['seam']]),'Exact angular seams')
    a,b=(v[di].ravel()/np.sqrt(48*len(arm)) for v in (base_angular,angular))
    center=float(b@b-a@a)
    half=float(2*np.sqrt(packet['self_motion']['gesture_jerk/interior/right_arm']['target_energy'])*np.linalg.norm(b-a))
    wrist_angle=rotation.from_matrix(geometry(refs[3])[0][FRAME,hand]).inv()*rotation.from_matrix(geometry(edit)[0][FRAME,hand])
    out.update(outcome='FINITE_DESCENT',replay=dict(prediction_sha256=pair.array_hash(edit),wrist_shift_m=shift.tolist(),
        primary_and_full_energy_deltas=baseline_audit,amplitude_error_delta_cm=amp,cartesian=costs,
        wrist_d3_target_mse_bounds=wrist_bounds,wrist_position_target_rms_delta_outer_cm=position_outer,
        pose_original_upper_rad=pose_upper,pose_original_cap_rad=gate['pose_cap_rad'],
        max_local_change_from_unedited_rad=float(orig.max()),local_hand_change_from_unedited_rad=float(wrist_angle.magnitude()),
        angular_target_mse_delta_outer_rad2_s6=[center-half,center+half],coordination_proxy=coord,
        normalized_edit=edit[FRAME,3*arm[-2]:3*arm[-1]+3].tolist(),same_hand_orientation=True,face_exact=True,seams_exact=True))
    return out


def main():
    start=time.monotonic()
    for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[var]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from assets import c010_e9_terminal_warm_window_owner as owner
    from utils import c010_arm_screen_metrics as metric
    state=joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Exact live unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='One strict tangent direction lowers next-window amplitude, wrist D2 and wrist D3.',
        controls='Frozen v1023, fixed elbow, upper arm, all other frames, face and world hand orientation.',
        step_m=STEP_M,max_finite_steps=1,resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,lp_iterations=50),
        stop='Keep claim and STOP on support, provenance, geometry, finite, RNG or time failure.',
        recovery='Resume from the existing claim, result or STOP.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        old=state
        for _ in range(6):
            old=med.bound_json(old['source_state'])
        result=analyze(*direct.load(old,metric,deps),metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_WRIST_TANGENT_TRADEOFF',
            seconds=round(elapsed,3),naturalness='UNKNOWN',coordination='UNKNOWN',contact='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
