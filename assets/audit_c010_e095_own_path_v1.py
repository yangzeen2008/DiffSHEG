"""Independent matrix-log, RK4 recurrence and Decimal readback, CPU only."""
import hashlib
import json
import math
import os
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_own_path_20261102'
DEFS=ROOT/'logs/c010_e095_regional_jerk_20261102/region_definition_v1.json'


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    b=Path(p).read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    began=time.monotonic()
    import numpy as np
    from scipy.spatial.transform import Rotation
    import psutil
    p=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    result=read(OUT/'own_path_result_v1.json');definitions=read(DEFS)
    recovery=read(OUT/'CPU_closure_recovery_v1.json')
    assert worker['model_calls']==4000 and owner['exit_code']==0
    assert recovery['resources_closed_now'] and recovery['owner_STOP_preserved']
    assert binding(OUT/'owner_result_v1.json')==recovery['owner_binding'] and binding(OUT/'worker_result_v1.json')==recovery['worker_binding']
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_PATH_READBACK',
        inputs=[binding(Path(__file__)),binding(OUT/'own_path_result_v1.json'),binding(OUT/'corner_energy_rows_v1.json')],
        method='All own RK4 state/output recurrences; independent relative rotation matrices/log for all33600 corner energies and actual windows; Decimal complete summaries',
        physical_absolute=1e-9,physical_relative=1e-7,recurrence_absolute=1e-5,recurrence_relative=2e-5,
        seconds_cap=120,new_model_calls=0,parameter_updates=0,labels_read=0,queued_actions=[]))
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        ref=z['reference_full_state'];rh=z['reference_history'];mask=z['history_mask'];times=z['model_times'][0];grid=z['solver_grid']
    with np.load(p['raw']['path'],allow_pickle=False) as z:raw={k:z[k] for k in z.files if k.startswith(('reference_','noise_'))}
    rw=np.stack([raw[f'reference_window_{i}'][0] for i in range(4)])
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    groups={r:definitions['groups'][r] for r in p['regions']}
    rows=read(OUT/'corner_energy_rows_v1.json')['records']
    key=lambda r:tuple(r[k] for k in ('model','corner','window','phase','region','step','stage'))
    lookup={key(r):r for r in rows};assert len(rows)==len(lookup)==33600
    oldfields={}
    for cap in p['old_fields']:
        with np.load(cap['output']['path'],allow_pickle=False) as z:oldfields[cap['model']]=z['field']
    def jerk(x):
        aa=(x[...,:141]*std+mean).astype(np.float64);shape=aa.shape[:-1]+(47,)
        matrices=Rotation.from_rotvec(aa.reshape(-1,3)).as_matrix().reshape(shape+(3,3))
        relative=np.swapaxes(matrices[...,:-1,:,:,:],-1,-2)@matrices[...,1:,:,:,:]
        velocity=Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(shape[:-2]+(shape[-2]-1,47,3))
        return velocity[...,2:,:,:]-2*velocity[...,1:-1,:,:]+velocity[...,:-2,:,:]
    physical_count=0;physical_max=0.;recurrence_count=0;recurrence_exact=0;recurrence_max=0.;actual_count=0
    def physical(a,b):
        nonlocal physical_count,physical_max
        physical_count+=1;physical_max=max(physical_max,abs(a-b));assert math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-9),(a,b)
    def recurrence(a,b):
        nonlocal recurrence_count,recurrence_exact,recurrence_max
        recurrence_count+=a.size;recurrence_exact+=int(np.array_equal(a,b));gap=np.abs(a-b);recurrence_max=max(recurrence_max,float(gap.max()))
        assert np.all(gap<=1e-5+2e-5*np.abs(b))
    phase=lambda w:[('cold_committed',slice(0,27))] if w==0 else [('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
    gj=jerk(rw);raw_checks=[];raw_identity_max=0.;free_output_max=0.
    for cap in worker['captures']:
        assert binding(Path(cap['output']['path']))==cap['output'];model=cap['model']
        with np.load(cap['output']['path'],allow_pickle=False) as z:d={k:z[k] for k in z.files}
        own=d['own_state'];history=d['own_history'];windows=d['own_windows']
        for w in range(4):
            state=raw[f'noise_initial_{w}'][0].copy();known=mask[w];noise=raw[f'noise_prefix_{w}'][0];prefix=history[w]
            clamp=lambda value,t:np.where(known,(1.-t)*prefix+t*noise,value)
            for step in range(50):
                t,nxt=map(float,grid[step:step+2]);dt=nxt-t;mid=(t+nxt)/2;f=d['field_CC'][w,step]
                x0=clamp(state,t);x1=clamp(x0+dt/2*f[0],mid);x2=clamp(x0+dt/2*f[1],mid);x3=clamp(x0+dt*f[2],nxt)
                for s,value in enumerate((x0,x1,x2,x3)):recurrence(value,own[w,step,s])
                state=x0+dt/6*(f[0]+2*f[1]+2*f[2]+f[3])
            recurrence(np.where(known,prefix,state),windows[w])
            if w:
                expected=np.zeros_like(prefix);expected[:20]=windows[w-1,10:30];recurrence(prefix,expected)
            assert np.array_equal(windows[w][known],history[w][known])
        corners=dict(RR=(ref,rh,oldfields[model]),CC=(own,history,d['field_CC']),
            CR=(np.where(mask[:,None,None],ref,own),rh,d['field_CR']),
            RC=(np.where(mask[:,None,None],own,ref),history,d['field_RC']))
        for corner,(state,hist,field) in corners.items():
            pred=np.where(mask[:,None,None],hist[:,None,None],state-times[...,None,None]*field);j=jerk(pred)
            for w in range(4):
                for ph,sl in phase(w):
                    for region,ids in groups.items():
                        energy=np.mean(np.sum(j[w,:,:,sl][:,:,:,ids]**2,axis=-1),axis=(-1,-2))
                        for step in range(50):
                            for s in range(4):physical(float(energy[step,s]),lookup[model,corner,w,ph,region,step,s]['energy'])
        oj=jerk(windows)
        for r in result['actual_output_windows']:
            if r['model']!=model:continue
            w=r['window'];sl=dict(phase(w))[r['phase']];ids=groups[r['region']]
            a=float(np.mean(np.sum(gj[w,sl][:,ids]**2,axis=-1)));b=float(np.mean(np.sum(oj[w,sl][:,ids]**2,axis=-1)))
            physical(a,r['baseline_energy']);physical(b,r['candidate_energy']);actual_count+=2
        integrals={name:np.zeros((4,34,192),dtype=np.float64) for name in ('M','S','H','I')}
        for window in range(4):
            for step in range(50):
                for stage,factor in enumerate((1,2,2,1)):
                    rr=oldfields[model][window,step,stage].astype(np.float64)
                    old=oldfields['e9'][window,step,stage].astype(np.float64)
                    cc=d['field_CC'][window,step,stage].astype(np.float64)
                    cr=d['field_CR'][window,step,stage].astype(np.float64);rc=d['field_RC'][window,step,stage].astype(np.float64)
                    terms=dict(M=rr-old,S=cr-rr,H=rc-rr,I=cc-cr-rc+rr)
                    raw_identity_max=max(raw_identity_max,float(np.max(np.abs(sum(terms.values())-(cc-old)))))
                    weight=(float(grid[step+1])-float(grid[step]))*factor/6
                    for name,v in terms.items():integrals[name][window]+=weight*v
        arm=[3*i+j for i in groups['arms'] for j in range(3)]
        for window in range(4):
            start=0 if window==0 else 20
            total=sum(integrals.values())[window];actual=(windows[window]-rw[window]).astype(np.float64)
            gap=np.abs(total[start:]-actual[start:]);free_output_max=max(free_output_max,float(gap.max()))
            assert np.all(gap<=1e-5+2e-5*np.abs(actual[start:]))
            saved=next(r for r in result['raw_integrated_account'] if r['model']==model and r['window']==window)
            raw_checks.append((saved['actual_free_output_closure_max'],float(gap.max())))
            aa={name:v[window,start:30][:,arm] for name,v in integrals.items()}
            ac=lambda value:value-np.mean(value,axis=0,keepdims=True)
            M=ac(aa['M']);T=ac(sum(aa.values()))
            for name,value in aa.items():
                dc=np.mean(value,axis=0,keepdims=True);v=ac(value);old=saved['terms'][name]
                for tag,target in [('RMS',np.sqrt(np.mean(value*value))),('DC_RMS',np.sqrt(np.mean(dc*dc))),('AC_RMS',np.sqrt(np.mean(v*v))),
                    ('signed_AC_projection_on_M',np.sum(v*M)/np.sum(M*M)),('signed_AC_projection_on_total',np.sum(v*T)/np.sum(T*T))]:
                    raw_checks.append((old[tag],float(target)))
        assert time.monotonic()-began<120
    decimal_rows=json.loads((OUT/'corner_energy_rows_v1.json').read_text('utf8'),parse_float=Decimal)['records']
    groups_d=defaultdict(list)
    for r in decimal_rows:groups_d[tuple(r[k] for k in ('model','corner','window','phase','region'))].append(r)
    scalar_count=0;scalar_max=0.
    def verify(a,b):
        nonlocal scalar_count,scalar_max
        a=float(a);b=float(b);scalar_count+=1;scalar_max=max(scalar_max,abs(a-b));assert math.isclose(a,b,rel_tol=4e-12,abs_tol=2e-11),(a,b)
    def energy(k,low=None,high=None):
        selected=groups_d[k]
        if low is not None:selected=[r for r in selected if r['flow_time']>=Decimal(str(low)) and (r['flow_time']<Decimal(str(high)) or high==1 and r['flow_time']==1)]
        mass=sum((r['quadrature_weight'] for r in selected),Decimal(0))
        return sum((r['quadrature_weight']*r['energy'] for r in selected),Decimal(0))/mass
    with localcontext() as ctx:
        ctx.prec=48
        for category in ('corner_pooled','corner_windows','corner_time_bins'):
            for r in result[category]:
                windows=[r['window']] if 'window' in r else ([0] if r['phase']=='cold_committed' else [1,2,3])
                e={c:sum((energy((r['model'],c,w,r['phase'],r['region']),r.get('low'),r.get('high')) for w in windows),Decimal(0))/len(windows) for c in ('RR','CC','CR','RC')}
                for c in e:verify(r['corners'][c],e[c])
                rr,cc,cr,rc=[e[c] for c in ('RR','CC','CR','RC')]
                for name,v in dict(S=cr-rr,H=rc-rr,I=cc-cr-rc+rr,B=cc-rr,percent_CC_vs_RR=100*(cc/rr-1)).items():verify(r[name],v)
        for r in result['actual_output_pooled']:
            selected=[x for x in result['actual_output_windows'] if all(x[k]==r[k] for k in ('model','phase','region'))]
            avg=lambda f:sum((Decimal(str(x[f])) for x in selected),Decimal(0))/len(selected)
            a,b=avg('baseline_energy'),avg('candidate_energy')
            for name,v in dict(baseline_energy=a,candidate_energy=b,delta=b-a,energy_percent_change=100*(b/a-1),RMS_percent_change=100*((b/a).sqrt()-1)).items():verify(r[name],v)
    for a,b in raw_checks:verify(a,b)
    verify(result['raw_field_identity_max'],raw_identity_max);verify(result['free_output_closure_max'],free_output_max)
    calls=[json.loads(line) for line in (OUT/'model_calls_v1.jsonl').read_text('utf8').splitlines()]
    assert [r['call'] for r in calls]==list(range(1,4001))
    assert {m:{kind:sum(r['model']==m and r['kind']==kind for r in calls) for kind in ('CC','CR','RC')} for m in ('control','low_lr')}=={
        'control':{'CC':800,'CR':600,'RC':600},'low_lr':{'CC':800,'CR':600,'RC':600}}
    assert not any(r['window']==0 and r['kind']!='CC' for r in calls)
    remaining=[]
    for pid,created in owner['observed_processes'].items():
        try:
            proc=psutil.Process(int(pid))
            if proc.create_time()==created and proc.is_running():remaining.append(pid)
        except psutil.NoSuchProcess:pass
    assert not remaining and all(r['frozen'] for r in worker['models'])
    receipt=dict(status='PASS',physical_scalar_checks=physical_count,corner_energy_checks=33600,actual_output_energy_checks=actual_count,
        maximum_physical_absolute_difference=physical_max,recurrence_scalars=recurrence_count,recurrence_exact_arrays=recurrence_exact,
        recurrence_max_absolute_difference=recurrence_max,Decimal_summary_checks=scalar_count,maximum_arithmetic_absolute_difference=scalar_max,
        raw_integral_scalar_checks=len(raw_checks)+2,raw_field_identity_max=raw_identity_max,free_output_closure_max=free_output_max,
        model_call_ledger=4000,process_identities_still_running=remaining,seconds=time.monotonic()-began,new_model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[])
    save('independent_audit_v1.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':main()
