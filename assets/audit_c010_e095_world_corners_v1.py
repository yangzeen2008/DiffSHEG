"""Independent quaternion/unordered-pair readback of saved world corners."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_world_corners_CPU_20261102'
SOURCE=ROOT/'logs/c010_e095_own_path_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
MODELS=('control','low_lr');CORNERS=('RR','CC','CR','RC')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2')


def read(p):return json.loads(Path(p).read_text('utf8'))


def binding(p):
    p=Path(p);return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not (OUT/'audit_plan_v1.json').exists();started=time.monotonic()
    write('audit_plan_v1.json',dict(status='FROZEN_BEFORE_FULL_WORLD_CORNER_READBACK',
        inputs=[binding(Path(__file__)),binding(OUT/'world_corner_arrays_v1.npz'),
                binding(OUT/'all240_world_corner_summaries_v1.json'),binding(OUT/'world_corner_result_v1.json')],
        method='Rebuild all FP32 clean predictions from saved fields; own quaternion chain FK; unique unordered point/bone differences instead of centered covariance; math.fsum weighted all summaries',
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0))
    import numpy as np
    plan=read(OUT/'plan_v1.json')
    for b in plan['inputs']:assert binding(b['path'])==b
    definition=read(WORLD/'geometry_definition_v1.json');source=definition['source'];paths=definition['hand_paths']
    mean,std=np.asarray(definition['mean']),np.asarray(definition['std']);C=np.asarray(definition['basis'])
    needed=sorted({0}|set(paths[0])|set(paths[1]));joint={n:i for i,n in enumerate(source['joint_nodes'])}
    p=read(SOURCE/'protocol_v1.json');arrays=np.load(OUT/'world_corner_arrays_v1.npz',allow_pickle=False)
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        states=z['reference_full_state'];times=z['model_times'][0];grid=z['solver_grid'];known=z['history_mask']
    for w,a,b in SPANS:assert not known[w,a:b].any()
    target=arrays['target_positions']
    with np.load(ROOT/'logs/c010_e095_local_regressions_CPU_20261102/world_positions_and_bones_v1.npz',allow_pickle=False) as z:
        assert np.array_equal(target,z['gt'][:,[path[-1] for path in paths]])
    weights=np.asarray([[-float(grid[k+1]-grid[k])*j/6 for j in (1,2,2,1)] for k in range(50)])
    # Main weights subtract after float64 promotion. Keep that original grid
    # arithmetic here too, rather than rounding the step difference in FP32.
    weights=np.asarray([[(float(grid[k])-float(grid[k+1]))*j/6 for j in (1,2,2,1)] for k in range(50)])
    assert np.max(np.abs(weights-arrays['weights']))<1e-15
    ii,jj=np.triu_indices(10,1)
    coords,coordmax,metriccount,metricmax=0,0.,0,0.
    def multiply(q,r):
        u,v=q[...,:3],r[...,:3]
        return np.concatenate((q[...,3:]*v+r[...,3:]*u+np.cross(u,v),q[...,3:]*r[...,3:]-np.sum(u*v,axis=-1,keepdims=True)),axis=-1)
    def fk(pred):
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
        return points,edges
    def verify(pred,expected_points,expected_metrics,si):
        nonlocal coords,coordmax,metriccount,metricmax
        points,edges=fk(pred)
        error=float(np.max(np.abs(points-expected_points)));assert error<1e-12,error
        coords+=points.size;coordmax=max(coordmax,error)
        dp=points[:,:,ii]-points[:,:,jj];db=edges[:,:,ii]-edges[:,:,jj]
        energy=np.mean(np.sum(dp*dp,axis=-1),axis=2)*10000
        diag=np.mean(np.sum(db*db,axis=(-1,-2)),axis=2)*10000
        gt=target[si*10:si*10+10];dt=gt[ii]-gt[jj]
        gtamp=np.sqrt(np.mean(np.sum(dt*dt,axis=-1),axis=0)*10000)
        amperr=np.abs(np.sqrt(energy)-gtamp)
        position=np.mean(np.sum((points-gt)**2,axis=-1),axis=2)*10000
        values=np.stack((energy,diag,energy-diag,amperr,position),axis=-1)
        error=float(np.max(np.abs(values-expected_metrics)));assert error<1e-8,error
        metriccount+=values.size;metricmax=max(metricmax,error)
    def clean(x,t,f):
        return np.subtract(x,np.multiply(t[...,None,None],f,dtype=np.float32),dtype=np.float32)
    with np.load(next(x['output']['path'] for x in p['old_fields'] if x['model']=='e9'),allow_pickle=False) as z:field=z['field']
    for si,(w,a,b) in enumerate(SPANS):verify(clean(states[w,:,:,a:b],times[w],field[w,:,:,a:b]),arrays['reference_points'][si],arrays['reference_metrics'][si],si)
    del field
    for mi,model in enumerate(MODELS):
        with np.load(SOURCE/(model+'_own_trace_v1.npz'),allow_pickle=False) as z:
            own=z['own_state'];fields={c:z['field_'+c] for c in ('CC','CR','RC')}
        with np.load(next(x['output']['path'] for x in p['old_fields'] if x['model']==model),allow_pickle=False) as z:fields['RR']=z['field']
        for ci,corner in enumerate(CORNERS):
            x=states if corner in ('RR','RC') else own
            for si,(w,a,b) in enumerate(SPANS):verify(clean(x[w,:,:,a:b],times[w],fields[corner][w,:,:,a:b]),arrays['points'][mi,ci,si],arrays['metrics'][mi,ci,si],si)
        del own,fields
    count,maxerror=0,0.
    def check(a,b):
        nonlocal count,maxerror
        d=abs(a-b);assert d<1e-8,(a,b,d);count+=1;maxerror=max(maxerror,d)
    for r in read(OUT/'all240_world_corner_summaries_v1.json')['records']:
        mi=MODELS.index(r['model']);si=r['global_start']//10;hi=0 if r['hand']=='LeftHand' else 1;w=r['window']
        if r['bin']=='all':use=np.ones((50,4),dtype=bool)
        elif r['bin'].startswith('steps_'):
            _,a,b=r['bin'].split('_');use=np.zeros((50,4),dtype=bool);use[int(a)-1:int(b)]=True
        else:
            _,a,b=r['bin'].split('_');a,b=float(a),float(b);use=(times[w]>=a)&((times[w]<b) if b<1 else (times[w]<=b))
        ww=(weights*use).ravel();mass=math.fsum(map(float,ww));check(mass,r['weight_mass'])
        for fi,field in enumerate(FIELDS):
            average=lambda v:math.fsum(float(a)*float(b) for a,b in zip(v.ravel(),ww))/mass
            base=average(arrays['reference_metrics'][si,:,:,hi,fi]);check(base,r['baseline'][field])
            q={c:average(arrays['metrics'][mi,ci,si,:,:,hi,fi]) for ci,c in enumerate(CORNERS)}
            for c in CORNERS:check(q[c],r['corners'][c][field])
            terms=dict(M=q['RR']-base,S=q['CR']-q['RR'],H=q['RC']-q['RR'],I=q['CC']-q['CR']-q['RC']+q['RR'])
            for c,v in terms.items():check(v,r['contrasts'][c][field])
            check(q['CC']-base,r['delta'][field]);check(sum(terms.values()),q['CC']-base)
    result=dict(status='PASS_COMPLETE_QUATERNION_WORLD_CORNERS_AND_WEIGHTED_READBACK',
        world_position_scalar_checks=coords,world_position_max_meters=coordmax,
        independent_world_metric_scalar_checks=metriccount,metric_max_absolute_difference=metricmax,
        aggregate_arithmetic_checks=count,aggregate_max_absolute_difference=maxerror,
        total_scalar_checks=coords+metriccount+count,new_model_calls=0,new_sampling=0,parameter_updates=0,
        new_metric_producer_calls=0,label_payload_reads=0,seconds=time.monotonic()-started,old_quality_STOP=True,queued_actions=[])
    write('independent_readback_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
