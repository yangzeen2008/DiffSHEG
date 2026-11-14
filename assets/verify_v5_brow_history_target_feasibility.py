# -*- coding: utf-8 -*-
"""Independent E106 numerical checks and KKT certificate for convex QP optima."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'assets'))
import audit_v5_brow_history_target_feasibility as audit
OUT=audit.OUT

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    assert not (OUT/'independent_verification.json').exists()
    protocol=audit.read(OUT/'protocol.json');audit.validate(protocol)
    summary=audit.read(OUT/'summary.json')
    with np.load(OUT/'targets.npz',allow_pickle=False) as npz:
        data={k:npz[k] for k in npz.files}
    assert data['history'].shape==(76,20,5) and data['truth'].shape==(76,34,5)
    rows={}
    for label,n in (('entry_only',3),('all_future',14)):
        sol=data[label]
        assert sol.shape==(76,14,5)
        valid=np.isfinite(sol).all(axis=(1,2))
        assert int(valid.sum())==summary['results'][label]['feasible_window_count']
        residuals=[];kkt=[];active_counts=[]
        for i in np.flatnonzero(valid):
            for ch in range(5):
                x=sol[i,:,ch];truth=data['truth'][i,:,ch]
                a,c=audit.matrix(data['history'][i,:,ch]);a=a[:n];c=c[:n]
                gtj=np.diff(truth,n=3)[17:17+n]
                tau=np.abs(gtj)+audit.SLACK
                lo=-tau-c;hi=tau-c
                C=np.vstack((a,-a,np.eye(14),-np.eye(14)))
                d=np.r_[hi,-lo,np.full(14,1-audit.EPS),np.full(14,-audit.EPS)]
                resid=float(np.max(C@x-d));residuals.append(resid)
                assert resid<=2e-7
                active=np.flatnonzero(d-C@x<=1e-6)
                dual,res=nnls(C[active].T,truth[20:]-x,maxiter=1000) if active.size else (np.array([]),float(np.linalg.norm(truth[20:]-x)))
                kkt.append(float(res));active_counts.append(int(active.size))
                assert res<=2e-5,('KKT violation',label,i,ch,res)
        distances=np.sqrt(np.mean((sol[:,:10]-data['truth'][:,20:30])**2,axis=(1,2)))
        np.testing.assert_array_equal(valid,[row['feasible'] for row in summary['results'][label]['per_window']])
        for i in np.flatnonzero(valid):
            assert abs(distances[i]-summary['results'][label]['per_window'][i]['commit_rmse'])<1e-12
        successes=valid&(distances<=.03+1e-8)
        rows[label]={'feasible_windows':int(valid.sum()),'min_commit_rmse_pass_windows':int(successes.sum()),
            'infeasible_windows':int((~valid).sum()),'fidelity_failed_feasible_windows':int(np.sum(valid&~successes)),
            'max_constraint_violation':max(residuals),'max_kkt_stationarity_residual':max(kkt),
            'max_active_constraints':max(active_counts),
            'per_chain_feasible':[int(valid[19*c:19*(c+1)].sum()) for c in range(4)],
            'per_chain_pass':[int(successes[19*c:19*(c+1)].sum()) for c in range(4)],
            'feasible_median_rmse':float(np.median(distances[valid])),
            'feasible_p90_rmse':float(np.quantile(distances[valid],.9)),
            'feasible_max_rmse':float(np.max(distances[valid]))}
    both=np.isfinite(data['entry_only']).all(axis=(1,2)) & np.isfinite(data['all_future']).all(axis=(1,2))
    old=np.sum((data['entry_only'][both]-data['truth'][both,20:])**2,axis=(1,2))
    new=np.sum((data['all_future'][both]-data['truth'][both,20:])**2,axis=(1,2))
    assert np.min(new-old)>-1e-7
    report={'status':'PASS','count':76,'source_count':len(protocol['source_hashes']),
       'independent_kkt_and_constraint_checks':rows,
       'full_objective_never_below_relaxed_entry_objective_on_shared_feasible_windows':True,
       'shared_feasible_windows':int(both.sum()),'max_negative_objective_difference':float(min(0,np.min(new-old))),
       'analysis_summary_sha256':digest(OUT/'summary.json'),'targets_sha256':digest(OUT/'targets.npz'),
       'meaning':'KKT residual plus primal feasibility certifies numerical optimum for each reported convex QP; cannot infer feasibility outside specified pointwise jerk envelope/range.'}
    (OUT/'independent_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
