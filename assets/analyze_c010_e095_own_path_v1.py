"""Same-case actual output and fixed-model state/history accounting, CPU only."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_own_path_20261102'
PRIOR=ROOT/'logs/c010_e095_common_state_20261102'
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
    p=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    recovery=read(OUT/'CPU_closure_recovery_v1.json')
    assert worker['model_calls']==4000 and owner['exit_code']==0
    assert recovery['status']=='PASS_CPU_CLOSURE_RECOVERY_NO_MODEL_RETRY' and recovery['resources_closed_now']
    assert binding(OUT/'owner_result_v1.json')==recovery['owner_binding'] and binding(OUT/'worker_result_v1.json')==recovery['worker_binding']
    definitions=read(DEFS);groups={name:definitions['groups'][name] for name in p['regions']}
    arm=[3*i+j for i in groups['arms'] for j in range(3)]
    save('analysis_plan_v1.json',dict(status='FROZEN_BEFORE_PATH_INTERPRETATION',
        inputs=[binding(Path(__file__)),binding(OUT/'worker_result_v1.json'),binding(DEFS),binding(OUT/'CPU_closure_recovery_v1.json')],
        outputs='All2 models,all4 corners,all4 windows,all800 stages; actual final-window energy separately',
        phases=dict(cold_committed='window0 indices0:27, endpoints3..29',conditioned_boundary='windows1..3 indices17:20, endpoints20..22',conditioned_interior='windows1..3 indices20:27, endpoints23..29'),
        averaging='Original positive abs(dt)*[1,2,2,1]/6 over all actual stages; equal3 conditioned windows. Four fixed time bins all retained.',
        energy='anchored x-tF with matching corner state and history; equal joint local SO3 vector frame-jerk energy, not objective error or quality',
        energy_contrast='S=E_CR-E_RR,H=E_RC-E_RR,I=E_CC-E_CR-E_RC+E_RR,B=E_CC-E_RR; signed finite contrasts, not universal cause fractions',
        raw_field_account='M=F_RR-F_E9,S=F_CR-F_RR,H=F_RC-F_RR,I=F_CC-F_CR-F_RC+F_RR; actual difference F_CC-F_E9=M+S+H+I',
        integral='Signed dt times RK4 weights on raw full192 fields; compare sum with actual free output delta. DC/AC on committed arm24, signed projections onto M_AC and total_AC.',
        closure_absolute=1e-5,closure_relative=2e-5,seconds_cap=120,new_model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[]))
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        ref=z['reference_full_state'];rh=z['reference_history'];mask=z['history_mask'];times=z['model_times'][0];grid=z['solver_grid']
    with np.load(p['raw']['path'],allow_pickle=False) as z:rw=np.stack([z[f'reference_window_{i}'][0] for i in range(4)])
    old_fields={}
    for cap in p['old_fields']:
        with np.load(cap['output']['path'],allow_pickle=False) as z:old_fields[cap['model']]=z['field']
    mean=np.asarray(definitions['mean'],dtype=np.float32);std=np.asarray(definitions['std'],dtype=np.float32)
    signed=np.diff(grid.astype(np.float64))[:,None]*np.array([[1,2,2,1]])/6
    positive=-signed
    assert abs(positive.sum()-1)<1e-12
    def jerk(value):
        aa=(value[...,:141]*std+mean).astype(np.float64);shape=aa.shape[:-1]+(47,)
        q=Rotation.from_rotvec(aa.reshape(-1,3)).as_quat().reshape(shape+(4,))
        a=q[...,:-1,:,:].copy();a[...,:3]*=-1;b=q[...,1:,:,:]
        v=a[...,3,None]*b[...,:3]+b[...,3,None]*a[...,:3]+np.cross(a[...,:3],b[...,:3])
        w=a[...,3]*b[...,3]-np.sum(a[...,:3]*b[...,:3],axis=-1)
        sign=np.where(w<0,-1.,1.);v*=sign[...,None];w*=sign;n=np.linalg.norm(v,axis=-1)
        scale=np.full_like(n,2.);np.divide(2*np.arctan2(n,w),n,out=scale,where=n>1e-12)
        return np.diff(v*scale[...,None],n=2,axis=-3)
    phases=lambda window:[('cold_committed',slice(0,27))] if window==0 else [
        ('conditioned_boundary',slice(17,20)),('conditioned_interior',slice(20,27))]
    rows=[];energies={};actual_rows=[];raw_account=[];raw_closure_max=0.;output_closure_max=0.;history_checks=0
    refjerk=jerk(rw)
    for cap in worker['captures']:
        assert time.monotonic()-began<120 and binding(Path(cap['output']['path']))==cap['output']
        model=cap['model']
        with np.load(cap['output']['path'],allow_pickle=False) as z:data={k:z[k] for k in z.files}
        cs=data['own_state'];ch=data['own_history'];cw=data['own_windows']
        assert not ch[0].any()
        for i in range(1,4):assert np.array_equal(ch[i,:20],cw[i-1,10:30]) and not ch[i,20:].any();history_checks+=1
        assert np.array_equal(cw[mask],ch[mask])
        corners={'RR':(ref,rh,old_fields[model]),'CC':(cs,ch,data['field_CC']),
            'CR':(np.where(mask[:,None,None],ref,cs),rh,data['field_CR']),
            'RC':(np.where(mask[:,None,None],cs,ref),ch,data['field_RC'])}
        for corner,(state,history,field) in corners.items():
            pred=np.where(mask[:,None,None],history[:,None,None],state-times[...,None,None]*field)
            j=jerk(pred)
            for window in range(4):
                for phase,sl in phases(window):
                    for region,ids in groups.items():
                        e=np.mean(np.sum(j[window,:,:,sl][:,:,:,ids]**2,axis=-1),axis=(-1,-2))
                        energies[model,corner,window,phase,region]=e
                        for step in range(50):
                            for stage in range(4):rows.append(dict(model=model,corner=corner,window=window,phase=phase,region=region,
                                step=step,stage=stage,flow_time=float(times[window,step,stage]),quadrature_weight=float(positive[step,stage]),energy=float(e[step,stage])))
        actual=jerk(cw)
        for window in range(4):
            for phase,sl in phases(window):
                for region,ids in groups.items():
                    energy=lambda a:float(np.mean(np.sum(a[window,sl][:,ids]**2,axis=-1)))
                    a,b=energy(refjerk),energy(actual)
                    actual_rows.append(dict(model=model,window=window,phase=phase,region=region,baseline_energy=a,candidate_energy=b,
                        delta=b-a,energy_percent_change=100*(b/a-1),RMS_percent_change=100*(math.sqrt(b/a)-1)))
        f={k:corner[2].astype(np.float64) for k,corner in corners.items()}
        terms=dict(M=f['RR']-old_fields['e9'].astype(np.float64),S=f['CR']-f['RR'],H=f['RC']-f['RR'],I=f['CC']-f['CR']-f['RC']+f['RR'])
        delta=f['CC']-old_fields['e9'].astype(np.float64)
        raw_closure_max=max(raw_closure_max,float(np.max(np.abs(sum(terms.values())-delta))))
        integrated={name:np.sum(value*signed[None,:,:,None,None],axis=(1,2)) for name,value in terms.items()}
        total=sum(integrated.values());actual_delta=(cw-rw).astype(np.float64)
        for window in range(4):
            a=0 if window==0 else 20;sl=slice(a,30)
            # Closure checks all free14 future frames, not just committed10.
            gap=np.abs(total[window,a:]-actual_delta[window,a:]);output_closure_max=max(output_closure_max,float(gap.max()))
            assert np.all(gap<=1e-5+2e-5*np.abs(actual_delta[window,a:]))
            arm_terms={k:v[window,sl][:,arm] for k,v in integrated.items()}
            total_arm=total[window,sl][:,arm];M=arm_terms['M'];MAC=M-M.mean(axis=0,keepdims=True);ACtotal=total_arm-total_arm.mean(axis=0,keepdims=True)
            row=dict(model=model,window=window,actual_free_output_closure_max=float(gap.max()),terms={})
            for name,v in arm_terms.items():
                dc=v.mean(axis=0,keepdims=True);ac=v-dc
                row['terms'][name]=dict(RMS=float(np.sqrt(np.mean(v*v))),DC_RMS=float(np.sqrt(np.mean(dc*dc))),AC_RMS=float(np.sqrt(np.mean(ac*ac))),
                    signed_AC_projection_on_M=float(np.sum(ac*MAC)/np.sum(MAC*MAC)) if np.sum(MAC*MAC) else None,
                    signed_AC_projection_on_total=float(np.sum(ac*ACtotal)/np.sum(ACtotal*ACtotal)) if np.sum(ACtotal*ACtotal) else None)
            raw_account.append(row)
        del f,terms,corners,j,pred,data
    assert len(rows)==33600 and len(actual_rows)==42
    def metrics(values):
        rr,cc,cr,rc=[values[k] for k in ('RR','CC','CR','RC')]
        return dict(corners=values,S=cr-rr,H=rc-rr,I=cc-cr-rc+rr,B=cc-rr,
            percent_CC_vs_RR=100*(cc/rr-1) if rr else None)
    pooled=[];windows=[];bins=[];actual_pooled=[]
    for model in ('control','low_lr'):
        for phase in ('cold_committed','conditioned_boundary','conditioned_interior'):
            support=[0] if phase=='cold_committed' else [1,2,3]
            for region in groups:
                average=lambda corner,weights:math.fsum(float(np.sum(energies[model,corner,i,phase,region]*weights[i])/weights[i].sum()) for i in support)/len(support)
                baseweights=np.broadcast_to(positive,times.shape)
                pooled.append(dict(model=model,phase=phase,region=region,**metrics({c:average(c,baseweights) for c in ('RR','CC','CR','RC')})))
                for window in support:windows.append(dict(model=model,window=window,phase=phase,region=region,
                    **metrics({c:float(np.sum(energies[model,c,window,phase,region]*positive)) for c in ('RR','CC','CR','RC')})))
                for lo,hi in zip(p['flow_bins'][:-1],p['flow_bins'][1:]):
                    allowed=(times>=lo)&((times<hi)|((hi==1)&(times==1)))
                    bins.append(dict(model=model,phase=phase,region=region,low=lo,high=hi,
                        **metrics({c:average(c,baseweights*allowed) for c in ('RR','CC','CR','RC')})))
                old=[r for r in actual_rows if r['model']==model and r['phase']==phase and r['region']==region]
                a=math.fsum(r['baseline_energy'] for r in old)/len(old);b=math.fsum(r['candidate_energy'] for r in old)/len(old)
                actual_pooled.append(dict(model=model,phase=phase,region=region,baseline_energy=a,candidate_energy=b,
                    delta=b-a,energy_percent_change=100*(b/a-1),RMS_percent_change=100*(math.sqrt(b/a)-1)))
    # Authenticate reused RR energies against the entire previous saved panel.
    old=read(PRIOR/'common_state_energy_rows_v1.json')['records'];prior={(r['model'],r['window'],r['step'],r['stage'],r['phase'],r['region']):r['self_energy'] for r in old}
    rr_max=0.;rr_count=0
    for row in rows:
        if row['corner']=='RR':
            key=tuple(row[k] for k in ('model','window','step','stage','phase','region'))
            gap=abs(row['energy']-prior[key]);rr_max=max(rr_max,gap);rr_count+=1;assert gap<1e-12
    save('corner_energy_rows_v1.json',dict(records=rows))
    result=dict(status='COMPLETE_SAME_CASE_E14_OWN_PATH_ACCOUNTING_NOT_QUALITY',corner_pooled=pooled,corner_windows=windows,corner_time_bins=bins,
        actual_output_windows=actual_rows,actual_output_pooled=actual_pooled,raw_integrated_account=raw_account,
        raw_field_identity_max=raw_closure_max,free_output_closure_max=output_closure_max,history_link_checks=history_checks,
        reused_RR_energy_checks=rr_count,reused_RR_energy_max_difference=rr_max,seconds=time.monotonic()-began,
        new_model_calls=0,labels_read=0,parameter_updates=0,queued_actions=[])
    save('own_path_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],actual_arms=[r for r in actual_pooled if r['region']=='arms'],
        corner_arms=[r for r in pooled if r['region']=='arms'],output_closure=output_closure_max),ensure_ascii=False))


if __name__=='__main__':main()
