"""Optimize the position difference on a fixed-D3, fixed-seam score slice."""

import os
import time
from pathlib import Path

from assets import c010_e9_right_history_next_wrist_ik_frame_46_capped_coupled_feasibility_seed as seed_run

direct, pair, med, joint = seed_run.direct, seed_run.pair, seed_run.med, seed_run.joint
SOURCE = seed_run.OUT / 'final_state.json'
OUT = direct.audit.ROOT / 'logs/c010_fm_e9_right_history_next_wrist_ik_frame_46_capped_position_nullspace_witnesses_LOCAL_20261113_v1'
UNIT = 'C010_FM_E9_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_POSITION_NULLSPACE_WITNESSES'
LIMIT = 45
SCORE_TOL = seed_run.SCORE_TOL
D3_VECTOR_TOL = 1e-9
OUTWARD = 1e-8


def solve(ref, edit, tracks, scores, seed, interval, metric, deps):
    from scipy.linalg import null_space

    np = deps['np']
    masks = deps['support']('cold_start',0)['masks']
    interior, seam = (masks[k].numpy() for k in ('interior','seam'))
    inner = deps['support']('cold_start',3)['masks']['interior'].numpy()
    pair.require((interior.sum(),seam.sum(),inner.sum())==(57,3,48), 'Exact public supports')
    y = np.array(seed['target_cm'])/np.sqrt(57)
    x = tracks[:,interior].reshape(6,-1)
    p = y[interior].ravel()
    n = len(p)
    lift = np.zeros((60,3,n))
    lift[interior] = np.eye(n).reshape(57,3,n)

    def d3(v):
        return (np.diff(v,n=3,axis=0)[inner]*np.sqrt(57/48)/(100*metric.DT**3)).reshape(144,*v.shape[2:])

    difference = x[1:]-x[0]
    constraints = np.vstack((difference,d3(lift)))
    kernel = null_space(constraints,rcond=1e-12)
    pair.require(kernel.shape[1]==22 and np.max(np.abs(constraints@kernel))<1e-10,
                 'Position/D3 kernel and rank verified')
    q = kernel.T@(p-x[0])
    invariant = p-kernel@q
    radius_sq = scores['interior'][0]-np.square(invariant-x[0]).sum()
    pair.require(radius_sq>0 and abs(radius_sq-q@q)<SCORE_TOL, 'Fixed-slice radius matches seed')
    r0,r1 = (m[interior].ravel() for m in (ref,edit))
    delta = r1-r0
    g = -2*kernel.T@delta
    g_norm = np.linalg.norm(g)
    pair.require(g_norm>1e-12, 'Position objective changes on the slice')
    constant = float((r1+r0-2*invariant)@delta)
    halfwidth = float(np.sqrt(radius_sq)*g_norm)
    original_d3 = d3(y)

    def verify(target,expected):
        residuals = {}
        for name,sel in (('interior',interior),('seam',seam),('full',np.ones(60,dtype=bool))):
            distances = np.square(tracks[:,sel]-target[sel]).sum(axis=(1,2))*57/sel.sum()
            residuals[name] = float(np.max(np.abs(distances-np.array(scores[name]))))
        td3 = d3(target)
        d3_norm = float(np.linalg.norm(td3))
        mismatch = float(np.linalg.norm(td3-original_d3))
        a,b = ref[interior]-target[interior], edit[interior]-target[interior]
        pos = float(np.square(b).sum()-np.square(a).sum())
        pair.require(max(residuals.values())<=SCORE_TOL and interval[0]<=d3_norm<=interval[1] and
                     mismatch<D3_VECTOR_TOL and np.array_equal(target[seam],y[seam]) and abs(pos-expected)<SCORE_TOL,
                     'Independent original constraint and objective replay')
        return dict(target_cm=(target*np.sqrt(57)).tolist(),position_mse_delta_cm2=pos,
                    score_max_residual_cm2=residuals,d3_rms_m_s3=d3_norm,d3_vector_residual_m_s3=mismatch)

    source = verify(y,seed['error_deltas']['position'])
    rows = {}
    for name,sign in (('minimum',-1),('maximum',1)):
        target = y.copy()
        target[interior] = (invariant+kernel@(sign*np.sqrt(radius_sq)*g/g_norm)).reshape(57,3)
        rows[name] = verify(target,constant+sign*halfwidth)
    return dict(seed=source,extrema=rows,kernel_dimension=kernel.shape[1],
        fixed_slice_radius_sq_cm2=float(radius_sq),fixed_slice_projection_norm=float(g_norm),
        fixed_slice_bounds_cm2=[constant-halfwidth-OUTWARD,constant+halfwidth+OUTWARD],
        both_position_signs_verified=rows['minimum']['position_mse_delta_cm2']<-seed_run.signs.MARGINS['position']
            and rows['maximum']['position_mse_delta_cm2']>seed_run.signs.MARGINS['position'],
        d3_interval_m_s3=interval)


def main():
    start = time.monotonic()
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from utils import c010_arm_screen_metrics as metric
    from assets import c010_e9_terminal_warm_window_owner as owner

    state = joint.read(SOURCE)
    pair.require(pair.file_hash(direct.audit.CURRENT)==state['current_sha256'] and state['next_single_unit']==UNIT and
                 not state['active_run'] and not owner.REAL.exists() and not owner.pending.RUN.exists(),
                 'Current unit and no active run')
    OUT.mkdir()
    pair.save(OUT/'claim.json',dict(unit=UNIT,source=direct.audit.admission.digest(SOURCE),
        implementation=direct.audit.admission.digest(Path(__file__)),case='04000/1234',
        hypothesis='Both signs of the position MSE difference occur with the v1028 seed D3 vector and seam positions fixed.',
        controls='Exact v1028 seed; 57 interior and 3 seam position frames, six public score trajectories, 48 D3 endpoints.',
        resources=dict(cpu_threads=1,gpu=False,limit_seconds=LIMIT,optimization_steps=0),
        verification=dict(score_tolerance_cm2=SCORE_TOL,d3_vector_tolerance_m_s3=D3_VECTOR_TOL,
                          sign_margin_cm2=seed_run.signs.MARGINS['position'],outward_allowance_cm2=OUTWARD),
        stop='Keep claim and STOP on provenance, support, closure, finite, RNG or time failure.',
        recovery='Read the existing result or STOP without duplicating the run.',**direct.COUNTS))
    try:
        deps = metric._dependencies()
        np,torch,fk=(deps[k] for k in ('np','torch','fk'))
        rng=torch.get_rng_state()
        v1027=med.bound_json(state['source_state'])
        v1026=med.bound_json(v1027['source_state'])
        v1025=med.bound_json(v1026['source_state'])
        v1024=med.bound_json(v1025['source_state'])
        ref,edit,(mean,_,std),skeleton,_,_,refs,pub,warm=direct.load(v1024,metric,deps)
        source=med.bound_json(state['result'])
        hashes={'v1007':pair.array_hash(ref),'v1023':pair.array_hash(edit)}
        pair.require(source['seed']['verified'] and hashes==source['prediction_hashes'],'Exact v1028 controls')
        node=skeleton['joint_nodes'][deps['names'].index('RHand')]
        def track(m):
            a=(m[:,:141].astype(np.float64)*std+mean).reshape(60,47,3)
            return fk(a,skeleton)[2][:,node]*100/np.sqrt(57)
        result=solve(track(ref),track(edit),np.stack([track(m) for m in refs]),
            seed_run.signs.previous.score_blocks(pub,warm),source['seed'],
            med.bound_json(v1026['result'])['d3_interval_m_s3'],metric,deps)
        elapsed=time.monotonic()-start
        pair.require(elapsed<=LIMIT and not torch.cuda.is_initialized() and torch.equal(rng,torch.get_rng_state()),
                     'Bounded CPU analysis')
        pair.save(OUT/'result.json',dict(status='COMPLETE_RIGHT_HISTORY_NEXT_WRIST_IK_FRAME_46_CAPPED_POSITION_NULLSPACE_WITNESSES',
            seconds=round(elapsed,3),prediction_hashes=hashes,coordination='UNKNOWN',naturalness='UNKNOWN',
            original_neural_final_rng_flags='UNKNOWN_PRESERVED',**result,**direct.COUNTS))
    except Exception as exc:
        pair.save(OUT/'STOP.json',dict(reason=str(exc),seconds=round(time.monotonic()-start,3),retry=False))
        raise


if __name__=='__main__':
    main()
