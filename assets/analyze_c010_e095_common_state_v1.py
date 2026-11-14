"""CPU readback of cross-checkpoint fields on a single frozen actual E9 path."""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_common_state_20261102'
PRIOR=ROOT/'logs/c010_e095_regional_jerk_20261102'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    b=Path(p).read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=read(OUT/'protocol_v1.json');w=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    assert owner['worker_tree_exited'] and owner['exit_code']==0 and w['model_calls']==2400
    definitions=read(PRIOR/'region_definition_v1.json')
    groups={k:definitions['groups'][k] for k in p['regions']}
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    for b in w['captures']:assert binding(Path(b['output']['path']))==b['output']
    save('analysis_plan_v1.json',dict(status='FROZEN_BEFORE_FIELD_INTERPRETATION',
        input_bindings=[binding(Path(__file__)),binding(OUT/'worker_result_v1.json'),binding(PRIOR/'region_definition_v1.json')],
        support=p['scope'],predicted_x0='float32 x-t*field, copied known E9 history; no ODE integration',
        phases=dict(cold_committed='window0 jerk indices0:27',conditioned_boundary='windows1..3 indices17:20',conditioned_interior='windows1..3 indices20:27'),
        primary='Equal3 conditioned windows, original positive RK4 quadrature of saved-state predicted-x0 local SO3 jerk energy',
        units='rad^2/frame^6; no dt scaling, no target reconstruction error or true conditional score',
        bins='[0,.25),[.25,.5),[.5,.75),[.75,1], all reported, no time selection',
        field_response='Raw normalized arm24 field delta DC/AC over new committed frames; RMS ratios and signed AC alignment, not jerk benefit or causal shares',
        seconds_cap=120,new_model_calls=0,parameter_updates=0,labels_read=0,queued_actions=[]))
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        x=z['reference_full_state'];hist=z['reference_history'];mask=z['history_mask'];times=z['model_times'][0];grid=z['solver_grid']
    assert x.shape==(4,50,4,34,192) and times.shape==(4,50,4)
    time_weights=np.abs(np.diff(grid.astype(np.float64)))[:,None]*np.array([1,2,2,1])[None,:]/6
    assert math.isclose(time_weights.sum(),1,rel_tol=0,abs_tol=1e-8)
    fields={}
    for r in w['captures']:
        with np.load(r['output']['path'],allow_pickle=False) as z:fields[r['model']]=z['field']
    def jerk(values):
        aa=(values[...,:141]*std+mean).astype(np.float64)
        shape=aa.shape[:-1]+(47,)
        q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(shape+(4,))
        a=q[...,:-1,:,:].copy();a[...,:3]*=-1;b=q[...,1:,:,:]
        v=a[...,3,None]*b[...,:3]+b[...,3,None]*a[...,:3]+np.cross(a[...,:3],b[...,:3])
        ww=a[...,3]*b[...,3]-np.sum(a[...,:3]*b[...,:3],axis=-1)
        sign=np.where(ww<0,-1.,1.);v*=sign[...,None];ww*=sign
        n=np.linalg.norm(v,axis=-1);scale=np.full_like(n,2.)
        np.divide(2*np.arctan2(n,ww),n,out=scale,where=n>1e-12)
        return np.diff(v*scale[...,None],n=2,axis=-3)
    rows=[];perwindow={}
    for model in ('e9','control','low_lr'):
        assert time.monotonic()-began<120
        pred=x-times[...,None,None]*fields[model]
        pred=np.where(mask[:,None,None],hist[:,None,None],pred)
        jp=jerk(pred)
        for window in range(4):
            phases=[('cold_committed',slice(0,27))] if window==0 else [
                ('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
            for phase,sl in phases:
                for region,ids in groups.items():
                    energy=np.mean(np.sum(jp[window,:,:,sl][:,:,:,ids]**2,axis=-1),axis=(-1,-2))
                    assert energy.shape==(50,4)
                    perwindow[model,window,phase,region]=float(np.sum(energy*time_weights))
                    for step in range(50):
                        for stage in range(4):rows.append(dict(model=model,window=window,phase=phase,region=region,step=step,stage=stage,
                            flow_time=float(times[window,step,stage]),quadrature_weight=float(time_weights[step,stage]),self_energy=float(energy[step,stage])))
    def compare(a,b):return dict(baseline_energy=a,candidate_energy=b,delta=b-a,energy_percent_change=100*(b/a-1) if a else None,
        RMS_percent_change=100*(math.sqrt(b/a)-1) if a else None)
    windows=[];pooled=[];bins=[]
    for candidate in ('control','low_lr'):
        for region in groups:
            for phase in ('cold_committed','conditioned_boundary','conditioned_interior'):
                support=[0] if phase=='cold_committed' else [1,2,3]
                for window in support:windows.append(dict(candidate=candidate,region=region,phase=phase,window=window,
                    **compare(perwindow['e9',window,phase,region],perwindow[candidate,window,phase,region])))
                avg=lambda m:math.fsum(perwindow[m,i,phase,region] for i in support)/len(support)
                pooled.append(dict(candidate=candidate,region=region,phase=phase,**compare(avg('e9'),avg(candidate))))
                for low,high in zip(p['flow_bins'][:-1],p['flow_bins'][1:]):
                    vals={}
                    for model in ('e9',candidate):
                        items=[]
                        for window in support:
                            rr=[r for r in rows if r['model']==model and r['window']==window and r['phase']==phase and r['region']==region
                                and low<=r['flow_time'] and (r['flow_time']<high or high==1 and r['flow_time']==1)]
                            mass=math.fsum(r['quadrature_weight'] for r in rr);assert mass>0
                            items.append(math.fsum(r['self_energy']*r['quadrature_weight'] for r in rr)/mass)
                        vals[model]=math.fsum(items)/len(items)
                    bins.append(dict(candidate=candidate,region=region,phase=phase,low=low,high=high,**compare(vals['e9'],vals[candidate])))
    response=[];arm=np.asarray(p['arm_coordinates'])
    for candidate in ('control','low_lr'):
        for window in range(4):
            a=0 if window==0 else 20;b=30
            base=fields['e9'][window,:,:,a:b][:,:,:,arm].astype(np.float64)
            delta=fields[candidate][window,:,:,a:b][:,:,:,arm].astype(np.float64)-base
            dc=delta.mean(axis=2,keepdims=True);ac=delta-dc;base_ac=base-base.mean(axis=2,keepdims=True)
            energy=lambda v:float(np.sum(np.mean(v*v,axis=(-1,-2))*time_weights))
            denom=energy(base_ac)
            cross=float(np.sum(np.mean(base_ac*ac,axis=(-1,-2))*time_weights))
            response.append(dict(candidate=candidate,window=window,field_delta_RMS=math.sqrt(energy(delta)),
                field_delta_DC_RMS=math.sqrt(energy(dc)),field_delta_AC_RMS=math.sqrt(energy(ac)),
                E9_field_AC_RMS=math.sqrt(denom),delta_AC_to_E9_AC_RMS=math.sqrt(energy(ac)/denom) if denom else None,
                signed_AC_projection=cross/denom if denom else None))
    assert len(rows)==12600 and len(pooled)==18 and len(windows)==42 and len(bins)==72
    save('common_state_energy_rows_v1.json',dict(records=rows))
    result=dict(status='COMMON_E9_PATH_RESPONSE_COMPLETE_NOT_CANDIDATE_QUALITY',pooled=pooled,windows=windows,time_bins=bins,
        raw_field_response=response,rows=len(rows),seconds=time.monotonic()-began,new_model_calls=0,parameter_updates=0,labels_read=0,
        limitation='Frozen actual E9 path, exposed one train source. E14 off-own-path field queries and predicted-x0 energies do not identify final E14 rollout, objective error, convergence or causal shares.',queued_actions=[])
    save('common_state_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],arms=[r for r in pooled if r['region']=='arms']),ensure_ascii=False))


if __name__=='__main__':main()
