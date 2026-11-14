"""Certify a local-angle cap for the frozen distal D2 experiment."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_distal_d2_rotation_bound as trial

ROOT, prior, pair, med, lock = trial.ROOT, trial.prior, trial.pair, trial.med, trial.lock
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_local_angle_cap_LOCAL_20261113_v1'
SOURCE = trial.OUT / 'final_state.json'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_LOCAL_ANGLE_CAP'
CAP = .02
ALLOWANCE = 1e-8
LIMIT = 45
COUNTS = lock.proximal.COUNTS


def center_rotation(state, deps, metric):
    np, fk = deps['np'], deps['fk']
    v1020 = med.bound_json(state['source_state'])
    equation = med.bound_json(v1020['result'])
    v1019 = med.bound_json(v1020['source_state'])
    last = med.bound_json(v1019['result'])
    v1018 = med.bound_json(v1019['source_state'])
    v1017 = med.bound_json(v1018['source_state'])
    first, second, (mean, _, std), skeleton, _, _ = lock.base.load_inputs(
        med.bound_json(v1017['source_state']), metric, deps)
    names = deps['names']
    arm = names.index('RArm1')
    hand = skeleton['joint_nodes'][names.index('RHand')]
    forearm = first.copy()
    cols = slice(3*arm, 3*(arm+1))
    forearm[lock.FRAME,cols] = second[lock.FRAME,cols]
    pair.require(pair.array_hash(first)==last['prediction_hashes']['v973'] and
                 pair.array_hash(forearm)==last['prediction_hashes']['forearm'], 'Exact frozen predictions')
    old, new = [fk((m[:,:141]*std+mean).reshape(60,47,3),skeleton) for m in (first,forearm)]
    q0 = new[1][lock.FRAME,hand] @ old[1][lock.FRAME,hand].T
    pair.require(np.allclose(q0.T@q0,np.eye(3),atol=1e-12,rtol=0) and abs(np.linalg.det(q0)-1)<1e-12,
                 'Valid SO(3) ball center')
    pair.require(np.array_equal(new[2][lock.FRAME,hand]-old[2][lock.FRAME,hand],equation['wrist_shift_m']),
                 'Exact frozen wrist shift')
    return q0, equation, last


def evaluate(q0, equation, previous, np, rotation, minimize):
    offsets, linear = (np.asarray(equation[key]) for key in ('offsets','linear'))
    shift = np.asarray(equation['wrist_shift_m'])
    k = equation['quadratic']
    pair.require(offsets.shape==linear.shape==(28,3) and equation['d2_count']==52 and
                 equation['affected_endpoints']==[46,47,48], 'Exact D2 support')
    a = shift-offsets
    constant = k*(np.square(a).sum(axis=1)+np.square(offsets).sum(axis=1)) + np.sum(linear*a,axis=1)
    coeff = np.einsum('ni,nj->nij',2*k*a+linear,offsets)

    def direct(q):
        d = shift+offsets@(q-np.eye(3)).T
        return k*np.square(d).sum(axis=1)+np.sum(linear*d,axis=1)

    def certificate(w):
        # Q=R Q0, so <C,Q>=<C Q0^T,R>. Rodrigues gives separate uniform
        # lower bounds for the skew and symmetric terms for all axes.
        f = np.einsum('n,nij->ij',w,coeff)@q0.T
        skew = np.array([f[2,1]-f[1,2], f[0,2]-f[2,0], f[1,0]-f[0,1]])
        sym = (f+f.T)/2
        skew_norm = float(np.linalg.norm(skew))
        curvature = float(np.trace(f)-np.linalg.eigvalsh(sym)[0])
        center = float(w@constant+np.trace(f))
        lower = center-skew_norm*np.sin(CAP)-max(0.,curvature)*(1-np.cos(CAP))-ALLOWANCE
        return dict(weights=w.tolist(),matrix=f.tolist(),center=center,skew_norm=skew_norm,
                    curvature=curvature,lower_bound=float(lower))

    center = direct(q0)
    pair.require(np.allclose(center,constant+np.einsum('nij,ij->n',coeff,q0),atol=1e-10,rtol=0),
                 'Exact affine parity at cap center')
    published = np.asarray(previous['derivative_costs']['2']['forearm']['finger_rms_delta'])
    pair.require(np.array_equal(center>0,published>0) and np.all(center>0), 'v1019 forearm-only parity')
    weights = np.eye(len(offsets))
    certificates = [certificate(w) for w in weights]
    uniform = np.full(len(offsets),1/len(offsets))
    opt = minimize(lambda w:-certificate(w)['lower_bound'], uniform, method='SLSQP',
        bounds=[(0.,1.)]*len(offsets), constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],
        options=dict(maxiter=100,ftol=1e-12))
    if np.isfinite(opt.x).all() and np.maximum(opt.x,0).sum()>0:
        w = np.maximum(opt.x,0)
        certificates.append(certificate(w/w.sum()))
    cert = max(certificates,key=lambda row:row['lower_bound'])

    def trial_energy(z):
        return direct(rotation.from_rotvec(z).as_matrix()@q0)

    fit = minimize(lambda z:z[3],np.r_[np.zeros(3),center.max()],method='SLSQP',
        jac=lambda _:np.array([0.,0.,0.,1.]),bounds=[(-CAP,CAP)]*3+[(None,None)],
        constraints=[dict(type='ineq',fun=lambda z:z[3]-trial_energy(z[:3])),
                     dict(type='ineq',fun=lambda z:CAP**2-z[:3]@z[:3])],
        options=dict(maxiter=100,ftol=1e-12))
    z = fit.x[:3]
    if not np.isfinite(z).all():
        z = np.zeros(3)
    z *= min(1.,CAP/max(1e-30,float(np.linalg.norm(z))))
    q = rotation.from_rotvec(z).as_matrix()@q0
    achieved = direct(q)
    maximum = float(achieved.max())
    pair.require(abs(np.linalg.det(q)-1)<1e-12 and np.max(np.abs(q.T@q-np.eye(3)))<1e-12 and
                 float(np.linalg.norm(z))<=CAP+1e-14 and cert['lower_bound']<=maximum,
                 'Bound and verified capped rotation agree')
    outcome = ('CERTIFIED_INFEASIBLE' if cert['lower_bound']>0 else
               'FEASIBLE_WITNESS' if maximum<-ALLOWANCE else 'UNKNOWN')
    return dict(outcome=outcome,cap_rad=CAP,allowance=ALLOWANCE,center_rotation=q0.tolist(),
                center_energy_delta=center.tolist(),descendant_names=equation['descendant_names'],
                certificate=cert,single_node_lower_bounds=[row['lower_bound'] for row in certificates[:len(offsets)]],
                candidate=dict(matrix=q.tolist(),rotvec_from_center=z.tolist(),max_energy_delta=maximum,
                               node_energy_delta=achieved.tolist(),success=bool(fit.success),iterations=int(fit.nit)),
                dual=dict(success=bool(opt.success),iterations=int(opt.nit)))


def main():
    start = time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from scipy.optimize import minimize
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner
    state=prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(), 'Current unit and no active model')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),
        implementation=prior.admission.digest(Path(__file__)),case='04000/1234',frame=lock.FRAME,
        hypothesis='Every rotation within 0.02 rad of the forearm-only hand orientation increases at least one distal D2 energy.',
        controls='Exact v973 and forearm-only center; same wrist, elbow, 28 descendants and full 52 D2 endpoints.',
        criteria='Verified positive Rodrigues lower bound proves infeasibility. Strict feasible witness requires an affected-motion cost audit.',
        cap_rad=CAP,outward_allowance=ALLOWANCE,
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,primal_maxiter=100,dual_maxiter=100),
        stop='Preserve claim and STOP on binding, support, rotation parity, finiteness, RNG or time failure.',
        recovery='Resume existing outcome or STOP without duplicate work.',**COUNTS))
    try:
        deps=metric._dependencies()
        torch=deps['torch']
        rng=torch.get_rng_state()
        center, equation, last=center_rotation(state,deps,metric)
        result=evaluate(center,equation,last,deps['np'],deps['Rotation'],minimize)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_LOCAL_ANGLE_CAP',
                  seconds=round(elapsed,3),**result,**COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
