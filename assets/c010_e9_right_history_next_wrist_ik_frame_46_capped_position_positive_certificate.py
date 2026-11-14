"""Bound the D3 energy needed for a nonnegative wrist position MSE difference."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_position_nullspace_witnesses as old

direct, pair, med, joint = old.direct, old.pair, old.med, old.joint
SOURCE = old.OUT/'final_state.json'
OUT = direct.audit.ROOT/'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_position_positive_certificate_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_POSITION_POSITIVE_CERTIFICATE'
LIMIT = 45
MAX_ITER = 160
ALLOW = 1e-7
SCORE_TOL = 1e-8
MARGIN = 1e-6


def solve(ref, edit, tracks, scores, seed_cm, interval, metric, deps):
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import brentq, minimize

    np = deps['np']
    masks = deps['support']('cold_start', 0)['masks']
    interior, seam = (masks[k].numpy() for k in ('interior', 'seam'))
    inner = deps['support']('cold_start', 3)['masks']['interior'].numpy()
    pair.require((interior.sum(), seam.sum(), inner.sum())==(57,3,48), 'Published support')
    lo, hi = interval
    desired = (lo+hi)/2

    def block(mask, costs, rank):
        x = tracks[:,mask].reshape(6,-1)
        diff = x[1:]-x[0]
        rhs = (costs[0]+np.square(diff).sum(1)-costs[1:])/2
        u,s,vt = np.linalg.svd(diff,full_matrices=True)
        pair.require(np.linalg.matrix_rank(diff)==rank,'Published score rank')
        shift = vt[:rank].T@((u[:,:rank].T@rhs)/s[:rank])
        r2 = float(costs[0]-shift@shift)
        pair.require(r2>0 and np.max(np.abs(diff@shift-rhs))<SCORE_TOL,'Affine score closure')
        return (x[0]+shift).reshape(-1,3),vt[rank:].T*np.sqrt(r2)

    ci,ni = block(interior,np.array(scores['interior']),5)
    cs,ns = block(seam,np.array(scores['seam'])*3/57,4)
    n = ni.shape[1]
    m = ns.shape[1]
    center = np.empty((60,3))
    center[interior],center[seam] = ci,cs
    basis = np.zeros((60,3,n+m))
    basis[interior,:,:n],basis[seam,:,n:] = ni.reshape(57,3,n),ns.reshape(3,3,m)

    def d3(v):
        return (np.diff(v,n=3,axis=0)[inner]*np.sqrt(57/48)/(100*metric.DT**3)).reshape(144,*v.shape[2:])

    A,y = d3(basis),d3(center)
    gram,b = A.T@A,A.T@y
    diff = (edit-ref)[interior].ravel()
    c = float(((edit+ref)[interior]-2*ci).ravel()@diff)
    g = -2*np.r_[ni.T@diff,np.zeros(m)]
    gnorm = np.linalg.norm(g)
    pair.require(gnorm>0,'Nonconstant position contrast')
    # Normalize the squared D3 objective to make its natural threshold one.
    gram,b,y2 = gram/desired**2,b/desired**2,float(y@y/desired**2)
    split = np.arange(n+m)<n

    def energy(z):
        v = (y+A@z)/desired
        return float(v@v),2*(b+gram@z)

    def norms(z):
        return np.array([z[:n]@z[:n],z[n:]@z[n:]])

    def norm_jac(z):
        return np.stack((2*z*split,2*z*~split))

    def lagrangian(log_weights):
        li,ls,mu = np.exp(log_weights)
        diag = np.where(split,li,ls)
        rhs = b-mu*g/(2*gnorm)
        Q = gram+np.diag(diag)
        z = -cho_solve(cho_factor(Q),rhs)
        residual = Q@z+rhs
        f = float(energy(z)[0]+li*(z[:n]@z[:n]-1)+ls*(z[n:]@z[n:]-1)-mu*(c+g@z)/gnorm)
        # For this quadratic the exact minimum is f(z)-r^T Q^{-1} r.
        correction = float(residual@residual/min(li,ls))
        gradient = np.r_[(norms(z)-1)*[li,ls],-mu*(c+g@z)/gnorm]
        return f,gradient,z,correction

    def objective(log_weights):
        f,j,_,_ = lagrangian(log_weights)
        return -f,-j

    initial = np.zeros(3)
    fit = minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=[(-14,10)]*3,
                   options=dict(maxiter=MAX_ITER,maxfun=2*MAX_ITER,ftol=1e-14,gtol=1e-10))
    selected = min((initial,fit.x),key=lambda x:objective(x)[0])
    dual,_,relaxed,residual_correction = lagrangian(selected)
    lower = (dual-residual_correction)*desired**2-ALLOW
    certified = lower>hi**2

    def verify(z):
        target = center+basis@z
        errors = {}
        for name,mask in (('interior',interior),('seam',seam),('full',np.ones(60,dtype=bool))):
            actual = np.square(tracks[:,mask]-target[mask]).sum((1,2))*57/mask.sum()
            errors[name] = float(np.max(np.abs(actual-np.array(scores[name]))))
        td3 = float(np.linalg.norm(d3(target)))
        value = float(np.square(edit[interior]-target[interior]).sum()-np.square(ref[interior]-target[interior]).sum())
        pair.require(abs(value-(c+g@z))<SCORE_TOL,'Direct position objective parity')
        return dict(d3_rms_m_s3=td3,score_max_residual_cm2=errors,position_mse_delta_cm2=value),target

    diagnostic = dict(lower_d3_energy_m2_s6=float(lower),published_upper_energy_m2_s6=float(hi**2),
        certificate=dict(weights=np.exp(selected).tolist(),minimizer=relaxed.tolist(),normalized_value=dual,
                         residual_correction=residual_correction,evaluations=int(fit.nfev)),
        relaxed_norms_sq=norms(relaxed).tolist(),relaxed_position_mse_delta_cm2=float(c+g@relaxed),
        attempts=[],witness=None)
    if certified:
        return dict(outcome='POSITIVE_EXCLUDED',**diagnostic)

    q = np.array(seed_cm)/np.sqrt(57)
    seed = np.r_[np.linalg.lstsq(ni,(q[interior]-ci).ravel(),rcond=None)[0],
                 np.linalg.lstsq(ns,(q[seam]-cs).ravel(),rcond=None)[0]]
    pair.require(np.max(np.abs(norms(seed)-1))<SCORE_TOL,'Verified starting radii')
    for start in (seed,relaxed):
        z0 = np.r_[start[:n]/np.linalg.norm(start[:n]),start[n:]/np.linalg.norm(start[n:])]
        result = minimize(energy,z0,jac=True,method='SLSQP',
            constraints=[dict(type='eq',fun=lambda z:norms(z)-1,jac=norm_jac),
                         dict(type='ineq',fun=lambda z:(c+g@z-2*MARGIN)/gnorm,jac=lambda _:g/gnorm)],
            options=dict(maxiter=MAX_ITER,ftol=1e-13))
        z = result.x
        record,_ = verify(z)
        diagnostic['attempts'].append(dict(iterations=int(result.nit),success=bool(result.success),**record))
        if max(record['score_max_residual_cm2'].values())>SCORE_TOL or record['position_mse_delta_cm2']<=MARGIN:
            continue
        if record['d3_rms_m_s3']<lo:
            # Move on a circle that fixes the position objective and both radii.
            axis = g[:n]/gnorm
            component = (z[:n]@axis)*axis
            u = z[:n]-component
            length = np.linalg.norm(u)
            probe = np.eye(n)[:,int(np.argmin(np.abs(axis)+np.abs(u)/length))]
            probe -= axis*(probe@axis)+u*(probe@u)/length**2
            v = probe*(length/np.linalg.norm(probe))

            def arc(angle):
                return np.r_[component+u*np.cos(angle)+v*np.sin(angle),z[n:]]

            if np.linalg.norm(y+A@arc(np.pi/2))>=desired:
                angle = brentq(lambda a:np.linalg.norm(y+A@arc(a))-desired,0,np.pi/2,xtol=1e-15)
                z = arc(angle)
                record,_ = verify(z)
        record,target = verify(z)
        if (max(record['score_max_residual_cm2'].values())<=SCORE_TOL and lo<=record['d3_rms_m_s3']<=hi
                and record['position_mse_delta_cm2']>MARGIN):
            diagnostic['witness'] = dict(target_cm=(target*np.sqrt(57)).tolist(),**record)
            return dict(outcome='POSITIVE_WITNESS',**diagnostic)
    return dict(outcome='UNRESOLVED',**diagnostic)


def main():
    start = time.monotonic()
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
        hypothesis='The full published constraint set excludes a nonnegative wrist position MSE difference.',
        controls='v1007 and v1023 fixed; six position distances on 57+3 frames, 48 D3 endpoints, full D3 norm interval.',
        method='Convex-ball Lagrangian lower bound for nonnegative position difference; up to two original-sphere witness attempts.',
        verification=dict(score_tolerance_cm2=SCORE_TOL,positive_margin_cm2=MARGIN,dual_outward_allowance_m2_s6=ALLOW),
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,max_iterations=MAX_ITER,max_dual_evaluations=2*MAX_ITER),
        stop='Preserve claim and STOP on binding, support, verification, finiteness, RNG or time failure.',
        recovery='Reuse result or STOP. Close this search after this bounded unit.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch,fk=(deps[k] for k in ('np','torch','fk'))
        rng=torch.get_rng_state()
        prior=med.bound_json(state['result'])
        source=state
        for _ in range(5):
            source=med.bound_json(source['source_state'])
        ref,edit,(mean,_,std),skeleton,_,_,refs,pub,warm=direct.load(source,metric,deps)
        hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)}
        pair.require(hashes==prior['prediction_hashes'],'Exact frozen predictions')
        node=skeleton['joint_nodes'][deps['names'].index('RHand')]
        def track(m):
            a=(m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            return fk(a,skeleton)[2][:,node]*100/np.sqrt(57)
        output=solve(track(ref),track(edit),np.stack([track(m) for m in refs]),
            old.seed_run.signs.previous.score_blocks(pub,warm),prior['seed']['target_cm'],
            prior['d3_interval_m_s3'],metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_POSITION_POSITIVE_CERTIFICATE',
            seconds=round(elapsed,3),prediction_hashes=hashes,coordination='UNKNOWN',naturalness='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**output,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
