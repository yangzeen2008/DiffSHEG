"""Construct a common-constraint wrist target before testing error signs."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_coupled_sign_witnesses as signs

direct, pair, med, joint = signs.direct, signs.pair, signs.med, signs.joint
SOURCE = signs.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_coupled_feasibility_seed_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_FEASIBILITY_SEED'
LIMIT = 45
MAX_EVAL = 120
SCORE_TOL = signs.SCORE_TOL
GOALS = dict(position=1e-4,d3=1e-2)


def solve(ref, edit, tracks, scores, prior, metric, deps, started):
    from scipy.linalg import null_space
    from scipy.optimize import brentq, least_squares, minimize

    np=deps['np']
    masks=deps['support']('cold_start',0)['masks']
    interior,seam=(masks[name].numpy() for name in ('interior','seam'))
    inner=deps['support']('cold_start',3)['masks']['interior'].numpy()
    lo,hi=prior['d3_interval_m_s3']
    desired=(lo+hi)/2
    pair.require((interior.sum(),seam.sum(),inner.sum())==(57,3,48),'Exact published supports')

    def block(mask,costs,expected):
        rows=tracks[:,mask].reshape(6,-1)
        diff=rows[1:]-rows[0]
        rhs=(costs[0]+np.square(diff).sum(1)-costs[1:])/2
        u,s,vt=np.linalg.svd(diff,full_matrices=True)
        rank=np.linalg.matrix_rank(diff)
        shift=vt[:rank].T@((u[:,:rank].T@rhs)/s[:rank])
        radius=costs[0]-shift@shift
        pair.require(rank==expected and radius>0 and max(abs(diff@shift-rhs))<SCORE_TOL,
                     'Exact score affine block')
        return (rows[0]+shift).reshape(-1,3),vt[rank:].T*np.sqrt(radius)

    yi,ni=block(interior,np.asarray(scores['interior']),5)
    ys,ns=block(seam,np.asarray(scores['seam'])*3/57,4)
    ni_dim,ns_dim=ni.shape[1],ns.shape[1]
    center=np.empty((60,3))
    center[interior],center[seam]=yi,ys
    basis=np.zeros((60,3,ni_dim+ns_dim))
    basis[interior,:,:ni_dim]=ni.reshape(57,3,-1)
    basis[seam,:,ni_dim:]=ns.reshape(3,3,-1)

    def d3(v):
        return (np.diff(v,n=3,axis=0)[inner]*np.sqrt(57/48)/(100*metric.DT**3)).reshape(144,*v.shape[2:])

    y,A=d3(center),d3(basis)
    da,db=d3(ref),d3(edit)
    pi=(edit-ref)[interior].ravel()
    g_pos=-2*np.r_[ni.T@pi,np.zeros(ns_dim)]
    g_d3=-2*A.T@(db-da)
    forms=dict(position=(float(((edit+ref)[interior]-2*yi).ravel()@pi),g_pos),
               d3=(float((da+db-2*y)@(db-da)),g_d3))
    block_i=np.arange(A.shape[1])<ni_dim
    block_s=~block_i
    gram,b=A.T@A,A.T@y

    def normalize(z):
        return np.r_[z[block_i]/np.linalg.norm(z[block_i]),z[block_s]/np.linalg.norm(z[block_s])]

    def equality(z):
        v=y+A@z
        return np.array([z[block_i]@z[block_i]-1,z[block_s]@z[block_s]-1,v@v/desired**2-1])

    def jacobian(z):
        return np.stack((2*z*block_i,2*z*block_s,2*(b+gram@z)/desired**2))

    def verify(z):
        target=center+basis@z
        errors={}
        for name,sel in (('interior',interior),('seam',seam),('full',np.ones(60,dtype=bool))):
            costs=np.square(tracks[:,sel]-target[sel]).sum(axis=(1,2))*57/sel.sum()
            errors[name]=float(np.max(np.abs(costs-np.asarray(scores[name]))))
        yd=d3(target)
        norm=float(np.linalg.norm(yd))
        values=dict(position=float(np.square(edit[interior]-target[interior]).sum()-
                                   np.square(ref[interior]-target[interior]).sum()),
                    d3=float(np.square(db-yd).sum()-np.square(da-yd).sum()))
        for key,(constant,g) in forms.items():
            pair.require(abs(values[key]-(constant+g@z))<SCORE_TOL,'Direct and affine objective parity')
        valid=max(errors.values())<=SCORE_TOL and lo<=norm<=hi
        return dict(verified=bool(valid),score_max_residual_cm2=errors,
                    d3_rms_m_s3=norm,error_deltas=values),target

    def clock():
        if time.monotonic()-started>LIMIT-3:
            raise TimeoutError('Bounded feasibility analysis reached deadline')

    def close_on_kernel(z,kernel):
        if abs(np.linalg.norm(z)-1)<1e-13:
            return z
        if np.linalg.norm(z)>1 or not kernel.shape[1]:
            return None
        # Remove the existing kernel component, then restore the block radius.
        part=z-kernel@(kernel.T@z)
        return part+np.sqrt(max(0.,1-part@part))*kernel[:,0]

    kernels=(null_space(A[:,block_i],rcond=1e-12),null_space(A[:,block_s],rcond=1e-12))
    raw=np.linalg.lstsq(A,-y,rcond=1e-12)[0]
    closed=[close_on_kernel(raw[mask],kernel) for mask,kernel in zip((block_i,block_s),kernels)]
    low=None
    if all(z is not None for z in closed):
        low=np.concatenate(closed)
    if low is None or np.linalg.norm(y+A@low)>=desired:
        def cost(z):
            v=y+A@z
            return float(v@v/desired**2),2*(b+gram@z)/desired**2
        fit=minimize(cost,normalize(raw),jac=True,method='SLSQP',
                     constraints=[dict(type='eq',fun=lambda z:equality(z)[:2],jac=lambda z:jacobian(z)[:2])],
                     options=dict(maxiter=MAX_EVAL,ftol=1e-12))
        low=normalize(fit.x)
        seed_method='block-sphere D3 minimization'
    else:
        seed_method='analytic block null-space radius closure'
    high=normalize(np.r_[np.ones(ni_dim),np.ones(ns_dim)])
    low_norm=float(np.linalg.norm(y+A@low))
    high_norm=float(np.linalg.norm(y+A@high))
    diagnostics=dict(block_nullities=[k.shape[1] for k in kernels],low_d3=low_norm,high_d3=high_norm,
                     unconstrained_block_norms=[float(np.linalg.norm(raw[m])) for m in (block_i,block_s)])
    if not low_norm<=desired<=high_norm:
        return dict(seed=None,diagnostics=diagnostics,witnesses={},attempts=[],
                    established=dict(position=False,d3=False))
    step=brentq(lambda u:np.linalg.norm(y+A@normalize((1-u)*low+u*high))-desired,0,1,
                xtol=1e-15,maxiter=MAX_EVAL)
    seed=normalize((1-step)*low+step*high)
    receipt,target=verify(seed)
    receipt.update(method=seed_method,target_cm=(target*np.sqrt(57)).tolist())
    pair.require(receipt['verified'],'Independent seed verification')
    witnesses,attempts={},[]
    for name,(constant,g) in forms.items():
        for sign in (-1,1):
            clock()
            goal=sign*GOALS[name]
            scale=max(np.linalg.norm(g),abs(goal))
            def residual(z):
                return np.r_[equality(z),(constant+g@z-goal)/scale]
            def jac(z):
                return np.vstack((jacobian(z),g/scale))
            fit=least_squares(residual,seed,jac=jac,max_nfev=MAX_EVAL,ftol=1e-14,xtol=1e-14,gtol=1e-14)
            verified,target=verify(fit.x)
            key=f'{name}_{sign:+d}'
            verified.update(key=key,evaluations=int(fit.nfev),residual_max=float(max(abs(residual(fit.x)))),
                            sign_verified=bool(verified['verified'] and sign*verified['error_deltas'][name]>signs.MARGINS[name]))
            attempts.append(verified)
            if verified['sign_verified']:
                witnesses[key]=dict(target_cm=(target*np.sqrt(57)).tolist(),**verified)
    return dict(seed=receipt,diagnostics=diagnostics,witnesses=witnesses,attempts=attempts,
                established={name:all(f'{name}_{s:+d}' in witnesses for s in (-1,1)) for name in forms})


def main():
    start=time.monotonic()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),
                 'Current unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='A verified common-constraint seed permits both signs for both wrist target error differences.',
        controls='v1007 and v1023 fixed; six existing position scores with 57+3 position frames and 48 D3 endpoints.',
        verification='Original position scores, full published D3 interval and signed error margins; synthetic targets only.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,max_evaluations_per_stage=MAX_EVAL),
        sign_goals=GOALS,score_tolerance_cm2=SCORE_TOL,sign_margins=signs.MARGINS,
        stop='Keep claim and STOP on binding, support, finiteness, verification, RNG or time failure.',
        recovery='Use the existing receipt. Failure to find a sign leaves it unresolved.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch,fk=(deps[k] for k in ('np','torch','fk'))
        rng=torch.get_rng_state()
        v1026=med.bound_json(state['source_state'])
        v1025=med.bound_json(v1026['source_state'])
        v1024=med.bound_json(v1025['source_state'])
        ref,edit,(mean,_,std),skeleton,_,_,refs,pub,warm=direct.load(v1024,metric,deps)
        prior=med.bound_json(v1026['result'])
        hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)}
        pair.require(hashes==prior['prediction_hashes'],'Exact prediction hashes')
        node=skeleton['joint_nodes'][deps['names'].index('RHand')]
        def track(m):
            a=(m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            return fk(a,skeleton)[2][:,node]*100/np.sqrt(57)
        result=solve(track(ref),track(edit),np.stack([track(m) for m in refs]),
                     signs.previous.score_blocks(pub,warm),prior,metric,deps,start)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded local CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_FEASIBILITY_SEED',
            seconds=round(elapsed,3),prediction_hashes=hashes,coordination='UNKNOWN',naturalness='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
