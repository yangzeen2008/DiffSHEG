"""Test the exact proper-rotation constraints for frame-46 distal D2."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_forearm_hand_orientation_lock as lock

ROOT, prior, pair, med = lock.base.ROOT, lock.prior, lock.pair, lock.med
SOURCE = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_feasibility_LOCAL_20261113_v3/final_state.json'
OUT = ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_distal_d2_rotation_bound_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_ROTATION_BOUND'
ALLOWANCE = 1e-8
LIMIT = 45
PRIMAL_ITERATIONS = 80
DUAL_ITERATIONS = 160


def evaluate(record, np, rotation, minimize):
    eye = np.eye(3)
    offsets = np.asarray(record['offsets'])
    shift = np.asarray(record['wrist_shift_m'])
    linear = np.asarray(record['linear'])
    k = record['quadratic']
    pair.require(offsets.shape == linear.shape == (28, 3) and record['d2_count'] == 52 and
                 record['affected_endpoints'] == [46, 47, 48], 'Exact frozen 28-node D2 support')
    a = shift - offsets
    # Orthogonality makes the squared rotated offset constant.
    const = k*(np.square(a).sum(axis=1)+np.square(offsets).sum(axis=1)) + (linear*a).sum(axis=1)
    coeff = np.einsum('ni,nj->nij', 2*k*a+linear, offsets)

    def energy(q):
        return const+np.einsum('nij,ij->n',coeff,q)

    def direct(q):
        displacement = shift + offsets@(q-eye).T
        return k*np.square(displacement).sum(axis=1)+(linear*displacement).sum(axis=1)

    def check(q):
        pair.require(np.max(np.abs(q.T@q-eye))<1e-12 and abs(np.linalg.det(q)-1)<1e-12 and
                     np.allclose(energy(q),direct(q),atol=1e-10,rtol=0), 'SO(3) and direct quadratic parity')

    def extremizer(matrix, maximize):
        sign = 1 if maximize else -1
        u, values, vt = np.linalg.svd(sign*matrix)
        parity = 1. if np.linalg.det(u@vt)>0 else -1.
        q = (u*np.array([1.,1.,parity]))@vt
        return q, sign*(values[0]+values[1]+parity*values[2])

    relaxed = eye+record['scale']*np.asarray(record['certificate']['anchor']).reshape(3,3)
    initial, _ = extremizer(relaxed,True)
    primal = []
    for start in (eye,initial):
        x = rotation.from_matrix(start).as_rotvec()
        fit = minimize(lambda z:z[3],np.r_[x,energy(start).max()],method='SLSQP',
            jac=lambda _:np.array([0.,0.,0.,1.]),
            bounds=[(-np.pi,np.pi)]*3+[(None,None)],
            constraints=[dict(type='ineq',fun=lambda z:z[3]-energy(rotation.from_rotvec(z[:3]).as_matrix()))],
            options=dict(maxiter=PRIMAL_ITERATIONS,ftol=1e-12))
        q = rotation.from_rotvec(fit.x[:3]).as_matrix()
        for candidate, kind in ((start,'start'),(q,'optimized')):
            check(candidate)
            delta = direct(candidate)
            primal.append(dict(matrix=candidate.tolist(),maximum=float(delta.max()),node_energy_delta=delta.tolist(),
                               kind=kind,success=bool(fit.success),iterations=int(fit.nit)))
    best = min(primal,key=lambda row:row['maximum'])

    def weighted(w):
        matrix = np.einsum('n,nij->ij',w,coeff)
        q, support = extremizer(matrix,False)
        value = float(w@const+support)
        return value, energy(q), matrix, q

    def objective(w):
        value, gradient, _, _ = weighted(w)
        return -value,-gradient

    uniform = np.full(len(offsets),1/len(offsets))
    previous = np.asarray(record['certificate']['weights'])
    dual = []
    for start in (uniform,previous):
        fit = minimize(objective,start,method='SLSQP',jac=True,bounds=[(0.,1.)]*len(offsets),
            constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda _:np.ones(len(offsets)))],
            options=dict(maxiter=DUAL_ITERATIONS,ftol=1e-12))
        for raw in (start,fit.x):
            w = np.maximum(raw,0)
            w /= w.sum()
            value, gradient, matrix, q = weighted(w)
            check(q)
            pair.require(abs(value-w@gradient)<1e-10,'Determinant-corrected support matches explicit rotation')
            dual.append(dict(weights=w.tolist(),matrix=matrix.tolist(),constant=float(w@const),
                             exact_affine_support=value,lower_bound=value-ALLOWANCE,rotation=q.tolist(),
                             success=bool(fit.success),iterations=int(fit.nit)))
    cert = max(dual,key=lambda row:row['lower_bound'])
    feasible = best['maximum'] < -ALLOWANCE
    infeasible = cert['lower_bound'] > 0
    pair.require(not (feasible and infeasible), 'Consistent rotation bounds')
    return dict(primal=primal,best=best,dual=dual,certificate=cert,
                outcome='FEASIBLE_WITNESS' if feasible else 'CERTIFIED_INFEASIBLE' if infeasible else 'UNKNOWN',
                allowance=ALLOWANCE)


def main():
    start=time.monotonic()
    for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[var]='1'
    state=prior.joint.read(SOURCE)
    pair.require(pair.file_hash(prior.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'], 'Current unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=prior.admission.digest(SOURCE),input=state['result'],
        implementation=prior.admission.digest(Path(__file__)),case='04000/1234',frame=46,
        hypothesis='There is no proper rotation with simultaneous D2 nonincrease for all 28 fixed descendants.',
        controls='Preserve fixed wrist shift, forearm, all other frames and local finger angles. Use all 52 D2 endpoints.',
        method='Exact affine form on SO(3), bounded local witness search and determinant-corrected global support of weighted affine form.',
        criteria='Verified negative maximum is a witness; positive outward weighted lower bound excludes every proper rotation.',
        resources=dict(cpu_threads=1,gpu=False,seconds=LIMIT,primal_starts=2,primal_maxiter=PRIMAL_ITERATIONS,
                       dual_starts=2,dual_maxiter=DUAL_ITERATIONS),
        stop='Preserve claim and STOP on receipt, closure, finiteness or time failure.',
        recovery='Resume from existing receipt or STOP. If a real witness exists, audit affected motion costs before use.',
        **lock.proximal.COUNTS))
    try:
        import numpy as np
        from scipy.optimize import minimize
        from scipy.spatial.transform import Rotation
        result=evaluate(med.bound_json(state['result']),np,Rotation,minimize)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT,'Bounded local analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_DISTAL_D2_ROTATION_BOUND',
            seconds=round(elapsed,3),**result,**lock.proximal.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
