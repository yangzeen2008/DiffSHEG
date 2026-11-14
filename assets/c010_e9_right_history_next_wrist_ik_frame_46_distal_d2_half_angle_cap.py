"""Evaluate the frozen distal D2 constraints at a half-sized hand-angle cap."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_local_angle_cap as parent
from assets.c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_rotation_bound_replay import replay

ROOT, prior, pair, med, lock = parent.ROOT, parent.prior, parent.pair, parent.med, parent.lock
SOURCE = parent.OUT / 'final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_half_angle_cap_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_HALF_ANGLE_CAP'
CAP = .01
REPLAY_MARGIN = 1e-6
ALLOWANCE = 1e-8
LIMIT = 45
COUNTS = parent.COUNTS


def evaluate(e, previous, np, rotation, minimize):
    eye = np.eye(3)
    q0 = np.asarray(previous['center_rotation'])
    p = np.asarray(e['offsets'])
    t = np.asarray(e['wrist_shift_m'])
    b = np.asarray(e['linear'])
    k = e['quadratic']
    pair.require(p.shape==b.shape==(28,3) and e['d2_count']==52 and e['affected_endpoints']==[46,47,48],
                 'Exact support')
    coeff = np.einsum('ni,nj->nij',2*k*(t-p)+b,p)
    relative = coeff@q0.T

    def direct(q):
        displacement=t+p@(q-eye).T
        return k*np.square(displacement).sum(axis=1)+np.sum(b*displacement,axis=1)

    center = direct(q0)
    pair.require(np.allclose(center,previous['center_energy_delta'],atol=1e-12,rtol=0), 'Exact previous center')

    def cert(weights):
        f = np.einsum('n,nij->ij',weights,relative)
        skew = np.array([f[2,1]-f[1,2],f[0,2]-f[2,0],f[1,0]-f[0,1]])
        curvature = max(0.,float(np.trace(f)-np.linalg.eigvalsh((f+f.T)/2)[0]))
        lower = float(weights@center-np.linalg.norm(skew)*np.sin(CAP)-curvature*(1-np.cos(CAP))-ALLOWANCE)
        return dict(weights=weights.tolist(),lower_bound=lower)

    w = np.full(28,1/28)
    fit = minimize(lambda x:-cert(x)['lower_bound'],w,method='SLSQP',bounds=[(0.,1.)]*28,
        constraints=[dict(type='eq',fun=lambda x:x.sum()-1)],options=dict(maxiter=120,ftol=1e-12))
    dual = [cert(w), *(cert(v) for v in np.eye(28))]
    if np.isfinite(fit.x).all() and np.maximum(fit.x,0).sum()>0:
        w = np.maximum(fit.x,0)
        dual.append(cert(w/w.sum()))
    certificate=max(dual,key=lambda x:x['lower_bound'])
    results=[]
    for radius in (CAP,CAP-REPLAY_MARGIN):
        def energy(z):
            return direct(rotation.from_rotvec(z).as_matrix()@q0)
        fit = minimize(lambda z:z[3],np.r_[np.zeros(3),center.max()],method='SLSQP',
            jac=lambda _:np.array([0.,0.,0.,1.]),bounds=[(-radius,radius)]*3+[(None,None)],
            constraints=[dict(type='ineq',fun=lambda z:z[3]-energy(z[:3])),
                         dict(type='ineq',fun=lambda z:radius**2-z[:3]@z[:3])],
            options=dict(maxiter=100,ftol=1e-12))
        z=fit.x[:3].copy()
        if not np.isfinite(z).all():
            z=np.zeros(3)
        z*=min(1.,radius/max(1e-30,float(np.linalg.norm(z))))
        q=rotation.from_rotvec(z).as_matrix()@q0
        delta=direct(q)
        pair.require(np.max(np.abs(q.T@q-eye))<1e-12 and abs(np.linalg.det(q)-1)<1e-12 and
                     rotation.from_matrix(q@q0.T).magnitude()<=radius+1e-12 and
                     certificate['lower_bound']<=delta.max(), 'Verified capped rotation and global lower bound')
        results.append(dict(radius_rad=radius,matrix=q.tolist(),node_energy_delta=delta.tolist(),
            maximum=float(delta.max()),success=bool(fit.success),iterations=int(fit.nit)))
    outcome = ('CERTIFIED_INFEASIBLE' if certificate['lower_bound']>0 else
               'FEASIBLE_WITNESS' if min(row['maximum'] for row in results)<-ALLOWANCE else 'UNKNOWN')
    return dict(outcome=outcome,certificate=certificate,candidates=results,cap_rad=CAP,allowance=ALLOWANCE)


def audit(state, outcome, equation, deps, metric):
    np, rotation, fk = (deps[key] for key in ('np','Rotation','fk'))
    v1021=med.bound_json(state['source_state'])
    v1020=med.bound_json(v1021['source_state'])
    v1019=med.bound_json(v1020['source_state'])
    v1018=med.bound_json(v1019['source_state'])
    v1017=med.bound_json(v1018['source_state'])
    first,second,stats,skeleton,_,_=lock.base.load_inputs(med.bound_json(v1017['source_state']),metric,deps)
    previous=med.bound_json(v1019['result'])
    boundary, margin = outcome['candidates']
    candidate=margin if margin['maximum']<-ALLOWANCE else boundary
    result=replay(first,second,stats,skeleton,deps,metric,previous,{'best':candidate},equation)
    pair.require(result['hand_local_delta_rad']<=CAP+1e-12, 'Replay passes declared hand cap')
    mean,_,std=stats
    hand=deps['names'].index('RHand')
    cols=slice(3*hand,3*hand+3)
    local0=first[lock.FRAME,cols]*std[cols]+mean[cols]
    native=np.asarray(result['hand_normalized'],dtype=np.float32).astype(np.float64)
    local1=native*std[cols]+mean[cols]
    quant_angle=float((rotation.from_rotvec(local0).inv()*rotation.from_rotvec(local1)).magnitude())
    forearm=deps['names'].index('RArm1')
    forearm_cols=slice(3*forearm,3*forearm+3)
    rounded=first.copy()
    rounded[lock.FRAME,forearm_cols]=second[lock.FRAME,forearm_cols].astype(np.float32)
    rounded[lock.FRAME,cols]=native
    points=[fk((m[:,:141]*std+mean).reshape(60,47,3),skeleton)[2] for m in (first,rounded)]
    nodes={node['name']:i for i,node in enumerate(skeleton['nodes'])}
    fingers=[nodes[k] for k in equation['descendant_names']]
    mask=deps['support']('cold_start',2)['masks']['interior'].numpy()
    energies=[np.square(np.diff(pos[:,fingers],n=2,axis=0)[mask]/metric.DT**2).sum(axis=-1).mean(axis=0)
              for pos in points]
    result.update(candidate_radius_rad=candidate['radius_rad'],
        rounded_edit_channels=dict(hand_local_angle_rad=quant_angle,hand_cap_margin_rad=CAP-quant_angle,
            max_distal_d2_energy_delta=float((energies[1]-energies[0]).max())),
        pose_gate_reference='v973 pairwise target bound only; original unedited-history gate unknown')
    return result


def main():
    start=time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from scipy.optimize import minimize
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),
                 'Exact live unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)),case='04000/1234',
        controls='Exact v1022 center, fixed wrist and elbow, all 52 D2 endpoints and 28 descendants.',
        hypothesis='A proper rotation within 0.01 rad keeps all distal D2 energies nonincreasing.',
        cap_rad=CAP,interior_replay_margin_rad=REPLAY_MARGIN,allowance=ALLOWANCE,
        quality_costs='Replay wrist amplitude and Cartesian D1-D3, arm angle and pose outer bounds, distal costs, face, seams, coordination proxies and isolated float32 edit-channel rounding.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,primal_iterations=100,dual_iterations=120),
        stop='Preserve claim and STOP on binding, support, parity, rotation, finite, RNG or time failure.',
        recovery='Use the existing claim, result or STOP and avoid duplicate execution.',**COUNTS))
    try:
        v1021=med.bound_json(state['source_state'])
        v1020=med.bound_json(v1021['source_state'])
        equation=med.bound_json(v1020['result'])
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        outcome=evaluate(equation,med.bound_json(state['result']),deps['np'],deps['Rotation'],minimize)
        report=None
        if outcome['outcome']=='FEASIBLE_WITNESS':
            report=audit(state,outcome,equation,deps,metric)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_HALF_ANGLE_CAP',
            seconds=round(elapsed,3),replay=report,**outcome,**COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
