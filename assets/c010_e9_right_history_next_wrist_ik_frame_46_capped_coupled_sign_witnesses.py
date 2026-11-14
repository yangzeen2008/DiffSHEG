"""Check both signs with synthetic targets satisfying all frozen wrist constraints."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_coupled_wrist_target as previous

direct, pair, med, joint = previous.direct, previous.pair, previous.med, previous.joint
SOURCE = previous.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_coupled_sign_witnesses_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_SIGN_WITNESSES'
LIMIT = 45
MAX_ITER = 120
SCORE_TOL = 1e-8
MARGINS = dict(position=1e-6, d3=1e-4)


def solve(ref, edit, tracks, scores, prior, metric, deps, started):
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    np = deps['np']
    masks = deps['support']('cold_start',0)['masks']
    interior, seam = (masks[k].numpy() for k in ('interior','seam'))
    mask3 = deps['support']('cold_start',3)['masks']['interior'].numpy()
    lo,hi = prior['d3_interval_m_s3']
    target_d3 = (lo+hi)/2
    pair.require(interior.sum()==57 and seam.sum()==3 and mask3.sum()==48, 'Exact supports')

    def block(mask,costs,rank_expected):
        x = tracks[:,mask].reshape(6,-1)
        rows = x[1:]-x[0]
        rhs = (costs[0]+np.square(rows).sum(axis=1)-costs[1:])/2
        u,s,vt = np.linalg.svd(rows,full_matrices=True)
        rank = np.linalg.matrix_rank(rows)
        pair.require(rank==rank_expected, 'Exact score rank')
        shift = vt[:rank].T @ ((u[:,:rank].T @ rhs)/s[:rank])
        radius_sq = float(costs[0]-shift@shift)
        pair.require(radius_sq>0 and np.max(np.abs(rows@shift-rhs))<SCORE_TOL, 'Score affine block closes')
        return (x[0]+shift).reshape(-1,3), vt[rank:].T*np.sqrt(radius_sq), radius_sq

    yi, ni, ri = block(interior,np.array(scores['interior']),5)
    ys, ns, rs = block(seam,np.array(scores['seam'])*3/57,4)
    ni_dim,ns_dim = ni.shape[1],ns.shape[1]
    center = np.empty((60,3))
    center[interior],center[seam] = yi,ys
    basis = np.zeros((60,3,ni_dim+ns_dim))
    basis[interior,:,:ni_dim] = ni.reshape(57,3,-1)
    basis[seam,:,ni_dim:] = ns.reshape(3,3,-1)

    def d3(v):
        return (np.diff(v,n=3,axis=0)[mask3]*np.sqrt(57/48)/(100*metric.DT**3)).reshape(144,*v.shape[2:])

    y, A = d3(center),d3(basis)
    da,db = d3(ref),d3(edit)
    diff = (edit-ref)[interior].ravel()
    forms = {
        'position':(float(((edit+ref)[interior]-2*yi).ravel()@diff),
                    -2*np.r_[ni.T@diff,np.zeros(ns_dim)]),
        'd3':(float((da+db-2*y)@(db-da)),-2*A.T@(db-da)),
    }
    gram,b = A.T@A,A.T@y
    block_i = np.arange(A.shape[1])<ni_dim
    block_s = ~block_i
    radius = np.where(block_i,ri,rs)

    def normalize(z):
        return np.r_[z[block_i]/np.linalg.norm(z[block_i]),z[block_s]/np.linalg.norm(z[block_s])]

    def equality(z):
        v=y+A@z
        return np.array([z[block_i]@z[block_i]-1,z[block_s]@z[block_s]-1,v@v/target_d3**2-1])

    def jacobian(z):
        return np.stack((2*z*block_i,2*z*block_s,2*(b+gram@z)/target_d3**2))

    constraint = dict(type='eq',fun=equality,jac=jacobian)

    def support_seed(direction, weights):
        seam_weight,d3_weight = weights
        diag = radius*np.where(block_i,1,seam_weight)
        Q = np.diag(diag)+d3_weight*gram
        chol = cho_factor(Q)
        shift = -d3_weight*cho_solve(chol,b)
        slack = ri+seam_weight*rs-(diag*np.square(shift)).sum()+d3_weight*(hi**2-np.square(y+A@shift).sum())
        inv = cho_solve(chol,direction)
        pair.require(slack>0 and direction@inv>0, 'Valid published support seed')
        return normalize(shift+np.sqrt(slack/(direction@inv))*inv)

    def verify(z):
        target = center+basis@z
        errors = {}
        for region,sel in (('interior',interior),('seam',seam),('full',np.ones(60,dtype=bool))):
            actual = np.square(tracks[:,sel]-target[sel]).sum(axis=(1,2))*57/sel.sum()
            errors[region] = float(np.max(np.abs(actual-np.array(scores[region]))))
        yd=d3(target)
        norm=float(np.linalg.norm(yd))
        delta_pos=float(np.square(edit[interior]-target[interior]).sum()-np.square(ref[interior]-target[interior]).sum())
        delta_d3=float(np.square(db-yd).sum()-np.square(da-yd).sum())
        return target,errors,norm,dict(position=delta_pos,d3=delta_d3)

    witnesses, attempts = {}, []
    for objective,(constant,g) in forms.items():
        for sign in (-1,1):
            if time.monotonic()-started>=LIMIT-2:
                raise TimeoutError('Bounded witness search reached its deadline')
            cert = next(c for c in prior['bounds'][objective]['certificates'] if c['sign']==sign)
            # Previous certificates support -2*g in the lower-bound case.
            z0 = support_seed(sign*g,cert['weights'])
            # SLSQP adjusts both position blocks and the D3 energy on the same target.
            direction = -sign*g/np.linalg.norm(g)
            fit = minimize(lambda z:float(direction@z),z0,jac=lambda _:direction,method='SLSQP',
                           constraints=[constraint],options=dict(maxiter=MAX_ITER,ftol=2e-13))
            target, errors, norm, values = verify(fit.x)
            ok = max(errors.values())<=SCORE_TOL and lo<=norm<=hi and sign*values[objective]>MARGINS[objective]
            key=f'{objective}_{sign:+d}'
            attempts.append(dict(key=key,iterations=int(fit.nit),optimizer_success=bool(fit.success),
                verified=bool(ok),score_max_residual_cm2=errors,d3_rms_m_s3=norm,error_deltas=values,
                affine_residual=float(abs(constant+g@fit.x-values[objective]))))
            if ok:
                pair.require(attempts[-1]['affine_residual']<SCORE_TOL,'Direct and affine objective parity')
                witnesses[key]=dict(target_cm=(target*np.sqrt(57)).tolist(),**attempts[-1])
    established={key:all(f'{key}_{sign:+d}' in witnesses for sign in (-1,1)) for key in forms}
    return dict(witnesses=witnesses,attempts=attempts,established=established,d3_interval_m_s3=[lo,hi],
                score_tolerance_cm2=SCORE_TOL,sign_margins=MARGINS)


def main():
    start=time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state=joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),'Current unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='Each wrist target error can take either sign under the same frozen published position and D3 constraints.',
        controls='Exactly v1007 and v1023, 6 position-score trajectories, 57 interior positions, 3 seam positions, 48 interior D3 endpoints.',
        verification='Six scores on each of full, interior and seam support, full published D3 norm interval, signed direct MSE margin.',
        max_iterations_per_sign=MAX_ITER,score_tolerance_cm2=SCORE_TOL,sign_margins=MARGINS,
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT),
        stop='Preserve claim and STOP on binding, support, finiteness, RNG or time failure.',
        recovery='Use existing result or STOP. Lack of a feasible search point does not rule out a sign.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch,fk=(deps[k] for k in ('np','torch','fk'))
        rng=torch.get_rng_state()
        v1025=med.bound_json(state['source_state'])
        v1024=med.bound_json(v1025['source_state'])
        ref,edit,(mean,_,std),skeleton,_,_,refs,pub,warm=direct.load(v1024,metric,deps)
        audited=med.bound_json(state['result'])
        hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)}
        pair.require(hashes==audited['prediction_hashes'],'Exact prior pair')
        node=skeleton['joint_nodes'][deps['names'].index('RHand')]
        def track(m):
            a=(m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            return fk(a,skeleton)[2][:,node]*100/np.sqrt(57)
        result=solve(track(ref),track(edit),np.stack([track(m) for m in refs]),
                     previous.score_blocks(pub,warm),audited,metric,deps,start)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_SIGN_WITNESSES',
            seconds=round(elapsed,3),prediction_hashes=hashes,coordination='UNKNOWN',naturalness='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
