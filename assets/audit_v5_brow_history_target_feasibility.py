# -*- coding: utf-8 -*-
"""E106: convex nearest-GT future brow target under actual generated history."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA'
PRIOR=BASE/'expression_bridge_gradients_v1'
CAPTURE=BASE/'brow_train_target_feasibility_v1'
OUT=BASE/'brow_history_target_feasibility_v1'
SELF=Path(__file__).resolve()
SLACK=.02
EPS=1e-6
MAX_SECONDS=180

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def validate(p):
    for rel,h in {**p['source_hashes'],**p['input_hashes']}.items():assert digest(ROOT/rel)==h,rel

def prepare():
    assert not OUT.exists(),'Preserve previous evidence'
    prev=read(PRIOR/'protocol.json');validate(prev)
    assert read(PRIOR/'completion.json')['status']=='COMPLETE_VERIFIED_DESCRIPTIVE'
    sources={**prev['source_hashes'],SELF.relative_to(ROOT).as_posix():digest(SELF)}
    files=[PRIOR/'protocol.json',PRIOR/'completion.json',PRIOR/'summary.json',
           CAPTURE/'protocol.json',CAPTURE/'train_data.npz',CAPTURE/'train_rolling.npy',
           BASE/'brow_jitter_locations_v1/summary.json']
    OUT.mkdir()
    write('protocol.json',{
        'experiment':'E106','kind':'CPU-only convex oracle target feasibility, not a model candidate',
        'source_hashes':sources,'input_hashes':{x.relative_to(ROOT).as_posix():digest(x) for x in files},
        'data':'All76conditional E100 windows, fourknown training clips, fixed actual generated previous20-frame history, exact aligned GT. First4 unconditional windows excluded.',
        'variable':'Each of5 brow coefficients independently chooses14 future values, frames20..33. History0..19 fixed to raw generated previous commits. Nonbrow51-5 and gesture141 future targets remain exact GT.',
        'target_envelope':'At each constrained endpoint, absolute physical coefficient/frame^3 third difference <= absolute aligned GT third difference + 0.02. Future coefficient in[1e-6,1-1e-6]. This additive tolerance is an engineering screen, not a perceptual threshold.',
        'optimizations':['entry-only: constrain endpoints20..22, optimize all14 future values per coefficient; this is a relaxed comparator','all-future: constrain endpoints20..33, optimize all14 future values per coefficient'],
        'objective':'Minimize sum of squared physical future deviation from exact GT, separately per coefficient, under linear inequalities and box bounds. Convex quadratic; deterministic linprog feasibility and SLSQP with analytic gradient. No target choice using generated future output.',
        'gate':'For all-future target require every conditional window commit20..29 brow RMSE<=0.03, future coefficients inrange, fourchain and pooled centered commit amplitude/GT in[0.8,1.2], and all14 future jerk RMS<=1.5*GT+1e-4 at pooled and each chain. Report mean-bias RMSE and all failures; no threshold/solver retuning after measurement.',
        'interpretation':'If entry-only nearest feasible target violates .03 in a window, every target obeying that entry envelope+range does so in this convex domain. Full target failure is only under this particular GT-relative pointwise jerk envelope, not a universal impossibility. Passing offline does not demonstrate model learnability or closed-loop improvement.',
        'budget':'180sec CPU; zero model calls, model loads, optimizer, parameter updates, candidate weights or new sampling; no reserved holdout.',
        'source_snapshot':'analysis_source.zip'})
    with zipfile.ZipFile(OUT/'analysis_source.zip','x') as z:z.write(SELF,SELF.relative_to(ROOT).as_posix())
    write('status.json',{'stage':'PREPARED'})
    print(json.dumps({'status':'PREPARED','source_count':len(sources),'windows':76}),flush=True)

def matrix(history):
    """For future x[0:14], jerk[j] = A[j]@x + c[j], j=20..33."""
    a=np.zeros((14,14),dtype=np.float64);c=np.zeros(14,dtype=np.float64)
    for row,end in enumerate(range(20,34)):
        for offset,coef in ((3,-1.),(2,3.),(1,-3.),(0,1.)):
            index=end-offset
            if index<20:c[row]+=coef*history[index]
            else:a[row,index-20]+=coef
    return a,c

def solve(gt,history,full):
    a,c=matrix(history)
    jgt=np.diff(gt,n=3)[17:31]
    assert jgt.shape==(14,)
    n=14 if full else 3
    m=a[:n];d=c[:n];tau=np.abs(jgt[:n])+SLACK
    lo=-tau-d;hi=tau-d
    bounds=[(EPS,1-EPS)]*14
    y=gt[20:34]
    feasible_y=np.max(np.maximum(m@y-hi,lo-m@y))<=1e-9 and np.all(y>=EPS) and np.all(y<=1-EPS)
    if feasible_y:return y.copy(),{'status':'GT_FEASIBLE','iterations':0,'constraint_residual':0.0}
    lp=linprog(np.zeros(14),A_ub=np.concatenate([m,-m]),b_ub=np.concatenate([hi,-lo]),bounds=bounds,method='highs')
    if not lp.success:return None,{'status':'INFEASIBLE','message':lp.message}
    start=np.clip(y,EPS,1-EPS)
    if np.max(np.maximum(m@start-hi,lo-m@start))>1e-10:start=lp.x
    result=minimize(lambda x:.5*np.sum((x-y)**2),start,jac=lambda x:x-y,
        bounds=Bounds(np.full(14,EPS),np.full(14,1-EPS)),
        constraints=[LinearConstraint(m,lo,hi)],method='SLSQP',
        options={'ftol':1e-12,'maxiter':300,'disp':False})
    x=np.asarray(result.x,dtype=np.float64)
    residual=max(np.max(m@x-hi),np.max(lo-m@x),EPS-np.min(x),np.max(x)-(1-EPS),0.)
    if not result.success or residual>2e-7 or not np.isfinite(x).all():
        return None,{'status':'SOLVER_STOP','message':str(result.message),'iterations':int(result.nit),'constraint_residual':float(residual)}
    return x,{'status':'OPTIMAL_NUMERIC','iterations':int(result.nit),'constraint_residual':float(residual)}

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2)))
def amplitude(x):return rms(x-x.mean(axis=-2,keepdims=True))
def metrics(target,gt,history):
    x=np.concatenate([history,target],axis=-2)
    j=np.diff(x,n=3,axis=-2)[...,17:31,:]
    gj=np.diff(gt,n=3,axis=-2)[...,17:31,:]
    return {'commit_rmse':rms(target[...,0:10,:]-gt[...,20:30,:]),
            'commit_mean_error_rms':rms((target[...,0:10,:]-gt[...,20:30,:]).mean(axis=-2)),
            'amplitude_ratio':amplitude(target[...,0:10,:])/amplitude(gt[...,20:30,:]),
            'all14_jerk_rms':rms(j),'all14_gt_jerk_rms':rms(gj),
            'all14_jerk_ratio':rms(j)/rms(gj),
            'entry_jerk_rms':rms(j[...,0:3,:]),'entry_gt_jerk_rms':rms(gj[...,0:3,:]),
            'min_future':float(target.min()),'max_future':float(target.max())}

def synthetic():
    h=np.linspace(.2,.5,20);g=np.r_[h,.5+np.arange(14)*.001]
    a,c=matrix(h)
    np.testing.assert_allclose(a@g[20:]+c,np.diff(g,n=3)[17:31],atol=1e-14)
    assert not a[:3,3:].any()
    y,info=solve(g,h,True)
    assert info['status']=='GT_FEASIBLE' and np.array_equal(y,g[20:])
    shifted=h+.2
    y,info=solve(g,shifted,False)
    assert info['status'] in ('OPTIMAL_NUMERIC','INFEASIBLE')
    if y is not None:
        a,c=matrix(shifted)
        assert np.max(abs((a@y+c)[:3])-abs(np.diff(g,n=3)[17:20]))<=SLACK+2e-7
    return {'status':'PASS','cases':['analytic difference matrix','entry constraints independent of frames23..33',
                                     'GT-history target returns exact GT','shifted history obeys bounds or is declared infeasible']}

def analyze():
    started=time.perf_counter();p=read(OUT/'protocol.json');validate(p)
    assert not (OUT/'summary.json').exists()
    checks=synthetic()
    raw=np.load(CAPTURE/'train_rolling.npy',allow_pickle=False)
    bank=np.load(CAPTURE/'train_data.npz',allow_pickle=False)
    gt_norm=bank['target'][...,141:146].astype(np.float64)
    pred_norm=raw[...,141:146].astype(np.float64)
    scale=bank['face_std'][:5].astype(np.float64);mean=bank['face_mean'][:5].astype(np.float64)
    gt=gt_norm*scale+mean;pred=pred_norm*scale+mean
    assert gt.shape==pred.shape==(4,20,34,5)
    np.testing.assert_array_equal(raw[:,1:,:20],raw[:,:-1,10:30])
    history=pred[:,1:,:20,:].reshape(76,20,5)
    truth=gt[:,1:,:,:].reshape(76,34,5)
    assert np.isfinite(history).all() and np.isfinite(truth).all()
    results={};solutions={};records={}
    for label,full in [('entry_only',False),('all_future',True)]:
        output=np.full((76,14,5),np.nan,dtype=np.float64)
        statuses=[];max_residual=0.;itermax=0
        for i in range(76):
            if time.perf_counter()-started>MAX_SECONDS:raise TimeoutError('E106 CPU time cap')
            for ch in range(5):
                out,info=solve(truth[i,:,ch],history[i,:,ch],full)
                statuses.append({'window':i,'chain':i//19,'offset':1+i%19,'channel':ch,**info})
                if out is not None:
                    output[i,:,ch]=out
                    max_residual=max(max_residual,info['constraint_residual'])
                    itermax=max(itermax,info['iterations'])
        feasible=np.isfinite(output).all(axis=(1,2))
        perwindow=[]
        for i in range(76):
            perwindow.append({'chain':i//19,'offset':1+i%19,'feasible':bool(feasible[i]),
                 'commit_rmse':rms(output[i,0:10]-truth[i,20:30]) if feasible[i] else None})
        data={'feasible_window_count':int(feasible.sum()),'infeasible_channels':sum(q['status']=='INFEASIBLE' for q in statuses),
              'solver_stop_channels':sum(q['status']=='SOLVER_STOP' for q in statuses),
              'max_constraint_residual':max_residual,'max_iterations':itermax,
              'per_window':perwindow}
        if feasible.all():
            shaped=output.reshape(4,19,14,5)
            h=history.reshape(4,19,20,5);g=truth.reshape(4,19,34,5)
            data['pooled']=metrics(shaped,g,h)
            data['by_chain']=[metrics(shaped[c],g[c],h[c]) for c in range(4)]
            fails=[w for w in perwindow if w['commit_rmse']>.03+1e-8]
            data['commit_rmse_failures']=len(fails)
            data['max_commit_rmse']=max(w['commit_rmse'] for w in perwindow)
            data['failed_window_examples']=sorted(fails,key=lambda v:v['commit_rmse'],reverse=True)[:10]
            data['amplitude_gate']=all(.8<=v['amplitude_ratio']<=1.2 for v in [data['pooled'],*data['by_chain']])
            data['jerk_gate']=all(v['all14_jerk_rms']<=1.5*v['all14_gt_jerk_rms']+1e-4 for v in [data['pooled'],*data['by_chain']])
            data['range_gate']=all(v['min_future']>=EPS-2e-7 and v['max_future']<=1-EPS+2e-7 for v in [data['pooled'],*data['by_chain']])
        else:
            data['commit_rmse_failures_among_feasible']=sum(w['commit_rmse']>.03+1e-8 for w in perwindow if w['feasible'])
        data['admission_pass']=bool(feasible.all() and data.get('commit_rmse_failures',1)==0 and data.get('amplitude_gate',False) and data.get('jerk_gate',False) and data.get('range_gate',False))
        results[label]=data;solutions[label]=output;records[label]=statuses
        write('status.json',{'stage':'RUNNING','finished':label,'elapsed_seconds':time.perf_counter()-started})
    # All alternatives have the same generated history. GT future gives the old hard return control.
    control=metrics(truth[:,20:34].reshape(4,19,14,5),truth.reshape(4,19,34,5),history.reshape(4,19,20,5))
    summary={'status':'COMPLETE_NUMERICALLY_VERIFIED','checks':checks,'controls':{'gt_future_hard_return':control},
             'results':results,'seconds':time.perf_counter()-started,'windows':76,'model_calls':0,'model_loads':0,'parameter_updates':0,
             'interpretation':'Convex per-channel nearest feasible targets under fixed pointwise jerk envelope and range; candidate rejected if all-future gate fails. Not proof all possible targets impossible.'}
    assert summary['seconds']<MAX_SECONDS
    validate(p)
    np.savez_compressed(OUT/'targets.npz',entry_only=solutions['entry_only'],all_future=solutions['all_future'],
                        truth=truth,history=history)
    write('solver_rows.json',records);write('summary.json',summary)
    write('completion.json',{'status':'COMPLETE_VERIFIED_DESCRIPTIVE','source_count':len(p['source_hashes']),
          'model_calls':0,'parameter_updates':0,'summary_sha256':digest(OUT/'summary.json'),
          'targets_sha256':digest(OUT/'targets.npz'),'admission_pass':results['all_future']['admission_pass']})
    write('status.json',{'stage':'COMPLETE_VERIFIED_DESCRIPTIVE'})
    print(json.dumps({'status':'PASS','seconds':summary['seconds'],
          'entry':{k:v for k,v in results['entry_only'].items() if k not in ('per_window','failed_window_examples','by_chain')},
          'full':{k:v for k,v in results['all_future'].items() if k not in ('per_window','failed_window_examples','by_chain')}},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','analyze'))
    a=parser.parse_args();prepare() if a.action=='prepare' else analyze()
