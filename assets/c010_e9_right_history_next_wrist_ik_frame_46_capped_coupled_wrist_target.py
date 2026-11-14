"""Bound both wrist errors on a shared, score-constrained target trajectory."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_direct_v1007_cost as direct

pair, med, joint = direct.pair, direct.med, direct.joint
SOURCE = direct.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_coupled_wrist_target_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_WRIST_TARGET'
LIMIT = 45
ALLOWANCE = 1e-8


def score_blocks(published,warm):
    packet = published['oracle_packet']
    names = ('right_history','baseline_history','own_history')
    positions = {region:[] for region in ('full','interior','seam')}
    for region in positions:
        key = f'position_RMS_error_cm/{region}/RightHand'
        a = packet['world_hand_errors'][key]
        values = [a,a+published['costs']['history_propagation']['world_hand_errors/'+key],
                  a-published['costs']['fixed_history']['world_hand_errors/'+key]]
        for name in names:
            pair.require(warm[name]['target_sha256']==packet['target_sha256'],'Common position target identity')
            values.append(warm[name]['costs']['world_hand_errors/'+key])
        positions[region] = [x*x for x in values]
    return positions


def solve(ref,edit,tracks,scores,d3_interval,metric,deps,position_prior,d3_prior):
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    np=deps['np']
    p0=deps['support']('cold_start',0)['masks']
    interior,seam=(p0[k].numpy() for k in ('interior','seam'))
    p3=deps['support']('cold_start',3)
    inner=p3['masks']['interior'].numpy()
    pair.require(int(interior.sum())==57 and int(seam.sum())==3 and int(inner.sum())==48,
                 'Original position and D3 supports')
    closure=60*np.array(scores['full'])-57*np.array(scores['interior'])-3*np.array(scores['seam'])
    pair.require(np.max(np.abs(closure))<1e-8,'Full and regional scores close')

    def block(mask,costs):
        x=tracks[:,mask].reshape(6,-1)
        rows=x[1:]-x[0]
        rhs=(costs[0]+np.square(rows).sum(1)-costs[1:])/2
        u,s,vt=np.linalg.svd(rows,full_matrices=True)
        rank=int(np.linalg.matrix_rank(rows))
        shift=vt[:rank].T@((u[:,:rank].T@rhs)/s[:rank])
        pair.require(np.allclose(rows@shift,rhs,atol=1e-9,rtol=1e-10),'Consistent published block constraints')
        radius=float(costs[0]-shift@shift)
        pair.require(radius>0,'Positive block radius')
        return x[0]+shift,vt[rank:].T,radius,rank

    yi,ni,ri,rank_i=block(interior,np.asarray(scores['interior']))
    ys,ns,rs,rank_s=block(seam,np.asarray(scores['seam'])*3/57)
    di,ds=ni.shape[1],ns.shape[1]
    center=np.empty((60,3))
    center[interior],center[seam]=yi.reshape(-1,3),ys.reshape(-1,3)
    N=np.zeros((60,3,di+ds))
    N[interior,:,:di],N[seam,:,di:]=ni.reshape(57,3,-1),ns.reshape(3,3,-1)

    def derivative(x):
        return (np.diff(x,n=3,axis=0)[inner]*np.sqrt(57/48)/(100*metric.DT**3)).reshape(144,*x.shape[2:])

    A,y=derivative(N),derivative(center)
    ad,bd=derivative(ref),derivative(edit)
    p_delta=(edit-ref)[interior].ravel()
    d_delta=bd-ad
    obj = {
        'position': (float(((edit+ref)[interior].ravel()-2*yi)@p_delta),np.r_[ni.T@p_delta,np.zeros(ds)],position_prior),
        'd3': (float((bd+ad-2*y)@d_delta),A.T@d_delta,d3_prior),
    }
    gram=A.T@A
    b=A.T@y
    y2=float(y@y)
    upper=float(d3_interval[1])
    unit=np.r_[np.ones(di),np.zeros(ds)]
    pair.require(upper>0 and np.isfinite(upper) and rank_i==5 and rank_s>=1,'Valid bound and support rank')

    # Position-only equality block and D3-norm-only reproduce the independent v1025 bounds.
    pc,pg,_=obj['position']
    pos_half=2*np.sqrt(ri)*np.linalg.norm(pg)
    dc=float((bd+ad)@d_delta)
    d_half=2*upper*np.linalg.norm(d_delta)
    pair.require(np.allclose([pc-pos_half,pc+pos_half],position_prior,atol=2e-8,rtol=0) and
                 np.allclose([dc-d_half,dc+d_half],d3_prior,atol=1e-8,rtol=0),'Independent v1025 bound parity')

    def support(g,logs):
        seam_weight,d3_weight=np.exp(logs)
        diag=unit+seam_weight*(1-unit)
        Q=np.diag(diag)+d3_weight*gram
        chol=cho_factor(Q,check_finite=False)
        shift=-d3_weight*cho_solve(chol,b,check_finite=False)
        # Evaluate the residual radius with nonnegative terms to avoid large cancellation.
        allowance=ri+seam_weight*rs-(diag*np.square(shift)).sum()+d3_weight*(upper**2-np.square(y+A@shift).sum())
        if allowance<=0:
            return None
        inv=cho_solve(chol,g,check_finite=False)
        norm=float(g@inv)
        if norm<=0:
            return None
        bound=float(g@shift+np.sqrt(allowance*norm))
        z=shift+np.sqrt(allowance/norm)*inv
        # The weighted support point need only satisfy the weighted inequality.
        lhs=float((diag*np.square(z)).sum()+d3_weight*np.square(y+A@z).sum())
        rhs=float(ri+seam_weight*rs+d3_weight*upper**2)
        return bound,z,lhs,rhs

    outputs={}
    for name,(constant,g,baseline) in obj.items():
        bounds,certs=[],[]
        for sign in (1.,-1.):
            def objective(logs):
                record=support(sign*g,logs)
                return record[0] if record else 1e12
            start=np.array([0.,-4.])
            fit=minimize(objective,start,method='L-BFGS-B',bounds=[(-15,12),(-22,10)],
                         options=dict(maxiter=60,maxfun=200,ftol=1e-13))
            log_weights=min((start,fit.x),key=objective)
            record=support(sign*g,log_weights)
            pair.require(record is not None,'Finite positive quadratic certificate')
            val,z,lhs,rhs=record
            pair.require(np.isfinite(val) and abs(lhs-rhs)<=1e-7*max(1.,rhs) and
                         abs(val-sign*g@z)<=1e-8,'Weighted ellipsoid support closure')
            bounds.append(constant-sign*2*(val+ALLOWANCE))
            certs.append(dict(sign=sign,weights=np.exp(log_weights).tolist(),support=val,
                weighted_lhs=lhs,weighted_rhs=rhs,evaluations=int(fit.nfev)))
        coupled=[max(bounds[0],baseline[0]),min(bounds[1],baseline[1])]
        pair.require(coupled[0]<=coupled[1],'Nonempty outward interval')
        outputs[name]=dict(standalone=baseline,coupled=coupled,width_reduction=1-(coupled[1]-coupled[0])/(baseline[1]-baseline[0]),
                           identified=coupled[1]<0 or coupled[0]>0,certificates=certs)
    return dict(bounds=outputs,position_block_ranks=[rank_i,rank_s],d3_interval_m_s3=d3_interval,
                score_closure=closure.tolist(),position_counts=[57,3],d3_endpoints=int(inner.sum()),
                position_seam_frames=np.flatnonzero(seam).tolist(),
                hypothesis_supported=any(x['identified'] for x in outputs.values()))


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
        hypothesis='At least one wrist target error sign is identified by the joint position and D3 norm constraints.',
        controls='Exactly v1007 and v1023, same six published position scores and same D3 norm upper limit for one target.',
        support='60 frames, 57 interior plus 3 seam position frames, all 48 interior D3 endpoints.',
        method='Nonnegative weighted position-block and D3 quadratic constraints, affine objectives and outward support verification.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,max_objective_evaluations_per_sign=200),
        stop='Preserve claim and STOP on binding, parity, support, finiteness, RNG or time failure.',
        recovery='Use the existing outcome or STOP; do not duplicate execution.',**direct.COUNTS))
    try:
        deps=metric._dependencies()
        np,torch,fk=(deps[k] for k in ('np','torch','fk'))
        rng=torch.get_rng_state()
        earlier=med.bound_json(state['source_state'])
        ref,edit,(mean,_,std),skeleton,anchors,_,refs,pub,warm=direct.load(earlier,metric,deps)
        audited=med.bound_json(state['result'])
        hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)}
        pair.require(hashes==audited['prediction_hashes'],'Exact prior pair')
        node=skeleton['joint_nodes'][deps['names'].index('RHand')]
        def track(m):
            a=(m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            return fk(a,skeleton)[2][:,node]*100/np.sqrt(57)
        inputs=np.stack([track(m) for m in refs])
        result=solve(track(ref),track(edit),inputs,score_blocks(pub,warm),
            anchors[936]['rows']['right']['interior']['target_intervals_m_s3'][0],metric,deps,
            audited['wrist_position']['bounds'],audited['wrist_d3']['bounds'])
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_COUPLED_WRIST_TARGET',
            seconds=round(elapsed,3),prediction_hashes=hashes,coordination='UNKNOWN',naturalness='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
