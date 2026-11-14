"""Independent quaternion and unordered-pair audit; no model/label access."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_state_carry_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
OLD=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
MODELS=('control','low_lr');VARIANTS=('carry_only','response_only');HANDS=('LeftHand','RightHand')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2')


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not (OUT/'audit_plan_v1.json').exists();started=time.monotonic()
    write('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_CARRY_READBACK',
        inputs=[binding(Path(__file__))]+[binding(OUT/n) for n in ('plan_v1.json','carry_response_arrays_v1.npz',
            'all240_carry_response_summaries_v1.json','carry_response_result_v1.json')],
        method='Own quaternion chain, unique unordered point/bone pair energy, math.fsum scalar aggregation; source FP32 reconstructions and raw rounding bound',
        metric_abs_tolerance=1e-8,position_tolerance_m=1e-12,CPU_seconds=180,RSS_bytes=1536<<20,
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0))
    import numpy as np
    import psutil
    for b in read(OUT/'plan_v1.json')['inputs']:assert binding(b['path'])==b
    definition=read(WORLD/'geometry_definition_v1.json');source=definition['source'];paths=definition['hand_paths']
    mean,std=np.asarray(definition['mean']),np.asarray(definition['std']);C=np.asarray(definition['basis'])
    needed=sorted({0}|set(paths[0])|set(paths[1]));joint={n:i for i,n in enumerate(source['joint_nodes'])}
    protocol=read(SOURCE/'protocol_v1.json')
    with np.load(protocol['trace']['path'],allow_pickle=False) as z:
        reference=z['reference_full_state'];times=z['model_times'][0];grid=z['solver_grid'];known=z['history_mask']
    with np.load(OUT/'carry_response_arrays_v1.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load(OLD/'world_corner_arrays_v1.npz',allow_pickle=False) as z:
        oldmetrics=z['metrics'];target=z['target_positions']
    assert np.array_equal(target,arrays['target_positions']) and np.array_equal(times,arrays['times'])
    weights=np.asarray([[(float(grid[k])-float(grid[k+1]))*j/6 for j in (1,2,2,1)] for k in range(50)])
    assert np.max(np.abs(weights-arrays['weights']))<1e-15
    for w,a,b in SPANS:assert not known[w,a:b].any()
    ii,jj=np.triu_indices(10,1)
    coords=metriccount=rawcount=0;coordmax=metricmax=rawmax=0.
    def multiply(q,r):
        u,v=q[...,:3],r[...,:3]
        return np.concatenate((q[...,3:]*v+r[...,3:]*u+np.cross(u,v),q[...,3:]*r[...,3:]-np.sum(u*v,axis=-1,keepdims=True)),axis=-1)
    def evaluate(pred,si):
        aa=(pred[...,:141].astype(np.float64)*std+mean).reshape(-1,47,3)
        norm=np.linalg.norm(aa,axis=-1,keepdims=True)
        local=np.concatenate((aa*.5*np.sinc(norm/(2*np.pi)),np.cos(norm/2)),axis=-1)
        world,pos,bones={},{},{}
        for n in needed:
            par=source['nodes'][n]['parent'];q=local[:,joint[n]] if n in joint else np.broadcast_to(np.asarray([0.,0,0,1]),(len(aa),4))
            if par<0:world[n]=q;pos[n]=np.zeros((len(aa),3))
            else:
                parent=world[par];v=np.asarray(source['nodes'][n]['offset'])/100
                world[n]=multiply(parent,q)
                bones[n]=v+2*np.cross(parent[:,:3],np.cross(parent[:,:3],v)+parent[:,3:]*v)
                pos[n]=pos[par]+bones[n]
        points=np.stack([pos[path[-1]]@C.T for path in paths],axis=1).reshape(50,4,10,2,3)
        edges=np.stack([np.stack([bones[n]@C.T for n in path],axis=1) for path in paths],axis=1).reshape(50,4,10,2,8,3)
        dp=points[:,:,ii]-points[:,:,jj];db=edges[:,:,ii]-edges[:,:,jj]
        energy=np.mean(np.sum(dp*dp,axis=-1),axis=2)*10000
        diag=np.mean(np.sum(db*db,axis=(-1,-2)),axis=2)*10000
        gt=target[si*10:si*10+10];dt=gt[ii]-gt[jj]
        gtamp=np.sqrt(np.mean(np.sum(dt*dt,axis=-1),axis=0)*10000)
        pose=np.mean(np.sum((points-gt)**2,axis=-1),axis=2)*10000
        return points,np.stack((energy,diag,energy-diag,np.abs(np.sqrt(energy)-gtamp),pose),axis=-1)
    savedraw=read(OUT/'all240_carry_response_summaries_v1.json')['raw_checks']
    for mi,model in enumerate(MODELS):
        with np.load(SOURCE/(model+'_own_trace_v1.npz'),allow_pickle=False) as z:own=z['own_state'];cr=z['field_CR']
        with np.load(next(x['output']['path'] for x in protocol['old_fields'] if x['model']==model),allow_pickle=False) as z:rr=z['field']
        for si,(w,a,b) in enumerate(SPANS):
            xr,xc=reference[w,:,:,a:b],own[w,:,:,a:b];t=times[w,:,:,None,None]
            product_rr=np.multiply(t,rr[w,:,:,a:b],dtype=np.float32);product_cr=np.multiply(t,cr[w,:,:,a:b],dtype=np.float32)
            preds=(np.subtract(xc,product_rr,dtype=np.float32),np.subtract(xr,product_cr,dtype=np.float32))
            yr=np.subtract(xr,product_rr,dtype=np.float32);yc=np.subtract(xc,product_cr,dtype=np.float32)
            dx=xc.astype(np.float64)-xr;df=-t.astype(np.float64)*(cr[w,:,:,a:b].astype(np.float64)-rr[w,:,:,a:b])
            residual=(yc.astype(np.float64)-yr)-(dx+df)
            bound=8*np.finfo(np.float32).eps*(1+np.abs(xr)+np.abs(xc)+np.abs(product_rr)+np.abs(product_cr))
            assert np.all(np.abs(residual)<=bound)
            rawcount+=residual.size;rawmax=max(rawmax,float(np.max(np.abs(residual))))
            r=next(r for r in savedraw if r['model']==model and r['global_start']==si*10)
            assert r['raw_identity_max_abs']==float(np.max(np.abs(residual)))
            assert np.array_equal(preds[1][times[w]==0],yr[times[w]==0]) and r['t0_response_exact_zero']
            for vi,pred in enumerate(preds):
                points,metrics=evaluate(pred,si)
                d=float(np.max(np.abs(points-arrays['points'][mi,vi,si])));assert d<1e-12
                coords+=points.size;coordmax=max(coordmax,d)
                d=float(np.max(np.abs(metrics-arrays['metrics'][mi,vi,si])));assert d<1e-8
                metriccount+=metrics.size;metricmax=max(metricmax,d)
            assert time.monotonic()-started<180 and psutil.Process().memory_info().rss<1536<<20
        del own,cr,rr
    count=0;maxerror=0.
    def check(a,b):
        nonlocal count,maxerror
        d=abs(a-b);assert d<1e-8,(a,b,d);count+=1;maxerror=max(maxerror,d)
    for r in read(OUT/'all240_carry_response_summaries_v1.json')['records']:
        mi=MODELS.index(r['model']);si=r['global_start']//10;hi=HANDS.index(r['hand']);w=r['window']
        use=np.ones((50,4),dtype=bool)
        if r['bin'].startswith('steps_'):
            _,a,b=r['bin'].split('_');use[:]=False;use[int(a)-1:int(b)]=True
        elif r['bin'].startswith('time_'):
            _,a,b=r['bin'].split('_');a,b=float(a),float(b);use=(times[w]>=a)&((times[w]<b) if b<1 else (times[w]<=b))
        ww=(weights*use).ravel();mass=math.fsum(map(float,ww));check(mass,r['weight_mass'])
        for fi,field in enumerate(FIELDS):
            average=lambda v:math.fsum(float(a)*float(b) for a,b in zip(v.ravel(),ww))/mass
            rr=average(oldmetrics[mi,0,si,:,:,hi,fi]);cr=average(oldmetrics[mi,2,si,:,:,hi,fi])
            u=average(arrays['metrics'][mi,0,si,:,:,hi,fi]);v=average(arrays['metrics'][mi,1,si,:,:,hi,fi])
            for k,val in dict(RR=rr,CR=cr,carry_only=u,response_only=v).items():check(val,r['values'][k][field])
            terms=dict(carry=u-rr,response=v-rr,interaction=cr-u-v+rr,total_S=cr-rr,response_on_carried=cr-u)
            for k,val in terms.items():check(val,r['contrasts'][k][field])
            check(terms['carry']+terms['response']+terms['interaction'],terms['total_S'])
    result=dict(status='PASS_INDEPENDENT_CARRY_RESPONSE_READBACK',world_position_scalar_checks=coords,
        world_position_max_meters=coordmax,independent_metric_scalar_checks=metriccount,metric_max_abs=metricmax,
        aggregate_arithmetic_checks=count,aggregate_max_abs=maxerror,raw_rounding_bound_scalar_checks=rawcount,
        raw_identity_max_abs=rawmax,total_scalar_checks=coords+metriccount+count+rawcount,
        seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,parameter_updates=0,
        new_metric_producer_calls=0,label_payload_reads=0,old_quality_STOP=True,queued_actions=[])
    write('independent_readback_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
