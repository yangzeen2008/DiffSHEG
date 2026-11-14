"""Independent full-support quaternion, factorial and execution-ledger readback."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_free_groups_20261102'
WORLD=ROOT/'logs/c010_e095_world_path_CPU_20261102'
MODELS=('control','low_lr');HANDS=('LeftHand','RightHand');READOUTS=('matched','fixed_own_carry')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2',
        'local_arm_pair_RMS_rad','local_arm_jerk_energy_rad2_per_frame6')
LABELS={1:'A',2:'G',4:'E',3:'AG',5:'AE',6:'GE',7:'AGE'}


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not (OUT/'audit_plan_v1.json').exists();started=time.monotonic()
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_GROUP_READBACK',
        inputs=[bind(Path(__file__))]+[bind(OUT/n) for n in ('group_readout_arrays_v1.npz','all480_group_summaries_v1.json','group_readout_result_v1.json')],
        method='Own quaternion FK and principal logs; unordered point/bone pairs; direct second increments; math.fsum; recursive factorial differences; independent assignment input hashes and exact9600 ledger',
        world_position_tolerance_m=1e-12,metric_absolute_tolerance=1e-8,CPU_seconds=240,RSS_bytes=2560<<20,
        new_model_calls=0,parameter_updates=0,label_payload_reads=0))
    import numpy as np
    import psutil
    p=read(OUT/'protocol_v1.json');worker=read(OUT/'worker_result_v1.json');owner=read(OUT/'owner_result_v1.json')
    assert worker['model_calls']==9600 and owner['status']=='COMPLETE_FREE_GROUP_ZERO_UPDATE' and owner['worker_tree_exited']
    assert worker['parameter_updates']==worker['backward_calls']==worker['labels_read']==worker['new_sampling']==0
    for b in p['input_bindings']+read(OUT/'analysis_plan_v2.json')['inputs']:assert bind(b['path'])==b
    for c in worker['captures']:assert bind(c['output']['path'])==c['output']
    running=[]
    for pid,created in owner['observed_processes'].items():
        try:
            if psutil.Process(int(pid)).create_time()==created:running.append(int(pid))
        except psutil.NoSuchProcess:pass
    assert not running
    ledger=[json.loads(line) for line in (OUT/'model_calls_v1.jsonl').read_text('utf8').splitlines()]
    expected=[dict(call=i+1,model=model,pattern=pat,window=w,step=s,stage=k)
        for i,(model,pat,w,s,k) in enumerate((m,pat,w,s,k) for m in MODELS for pat in range(1,7) for w in range(4) for s in range(50) for k in range(4))]
    assert ledger==expected and all(s['frozen'] and s['calls']==4800 for s in worker['states'])
    definition=read(WORLD/'geometry_definition_v1.json');source=definition['source'];paths=definition['hand_paths']
    mean,std=np.asarray(definition['mean']),np.asarray(definition['std']);C=np.asarray(definition['basis'])
    needed=sorted({0}|set(paths[0])|set(paths[1]));joint={n:i for i,n in enumerate(source['joint_nodes'])}
    with np.load(p['trace']['path'],allow_pickle=False) as z:
        ref=z['reference_full_state'];times=z['model_times'][0];grid=z['solver_grid'];known=z['history_mask']
    with np.load(OUT/'group_readout_arrays_v1.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    weights=np.asarray([[(float(grid[k])-float(grid[k+1]))*j/6 for j in (1,2,2,1)] for k in range(50)])
    assert np.array_equal(weights,arrays['weights']) and np.array_equal(times,arrays['times'])
    target=arrays['target_positions'];ii,jj=np.triu_indices(10,1)
    coords=metriccount=inputchecks=exprchecks=cold_identity_checks=0;coordmax=metricmax=0.
    def multiply(q,r):
        u,v=q[...,:3],r[...,:3]
        return np.concatenate((q[...,3:]*v+r[...,3:]*u+np.cross(u,v),q[...,3:]*r[...,3:]-np.sum(u*v,axis=-1,keepdims=True)),axis=-1)
    def conjugate(q):
        r=q.copy();r[...,:3]*=-1;return r
    def quat(aa):
        norm=np.linalg.norm(aa,axis=-1,keepdims=True)
        return np.concatenate((aa*.5*np.sinc(norm/(2*np.pi)),np.cos(norm/2)),axis=-1)
    def log(q):
        q=q*np.where(q[...,3:]<0,-1.,1.);v=q[...,:3];n=np.linalg.norm(v,axis=-1)
        scale=np.full_like(n,2.);np.divide(2*np.arctan2(n,q[...,3]),n,out=scale,where=n>1e-12)
        return v*scale[...,None]
    def evaluate(pred,si):
        aa=(pred[...,:141].astype(np.float64)*std+mean).reshape(-1,47,3);local=quat(aa)
        world,pos,bones={},{},{}
        for n in needed:
            par=source['nodes'][n]['parent'];q=local[:,joint[n]] if n in joint else np.broadcast_to(np.asarray([0.,0,0,1]),(len(aa),4))
            if par<0:world[n]=q;pos[n]=np.zeros((len(aa),3))
            else:
                parent=world[par];v=np.asarray(source['nodes'][n]['offset'])/100
                world[n]=multiply(parent,q);bones[n]=v+2*np.cross(parent[:,:3],np.cross(parent[:,:3],v)+parent[:,3:]*v)
                pos[n]=pos[par]+bones[n]
        points=np.stack([pos[path[-1]]@C.T for path in paths],axis=1).reshape(50,4,10,2,3)
        edges=np.stack([np.stack([bones[n]@C.T for n in path],axis=1) for path in paths],axis=1).reshape(50,4,10,2,8,3)
        dp=points[:,:,ii]-points[:,:,jj];db=edges[:,:,ii]-edges[:,:,jj]
        energy=np.mean(np.sum(dp*dp,axis=-1),axis=2)*10000;diag=np.mean(np.sum(db*db,axis=(-1,-2)),axis=2)*10000
        gt=target[si*10:si*10+10];dgt=gt[ii]-gt[jj]
        gtamp=np.sqrt(np.mean(np.sum(dgt*dgt,axis=-1),axis=0)*10000)
        pose=np.mean(np.sum((points-gt)**2,axis=-1),axis=2)*10000
        laa=(pred[...,:141]*std.astype(np.float32)+mean.astype(np.float32)).astype(np.float64).reshape(50,4,10,47,3)
        extras=[]
        for ids in ([25,26,27,28],[3,4,5,6]):
            q=quat(laa[:,:,:,ids]);body=log(multiply(conjugate(q[:,:,:-1]),q[:,:,1:]))
            j=body[:,:,2:]-2*body[:,:,1:-1]+body[:,:,:-2]
            je=np.mean(np.sum(j*j,axis=-1),axis=(2,3))
            pairlog=log(multiply(conjugate(q[:,:,ii]),q[:,:,jj]))
            amp=np.sqrt(np.mean(np.sum(pairlog*pairlog,axis=-1),axis=(2,3)))
            extras.append(np.stack((amp,je),axis=-1))
        return points,np.concatenate((np.stack((energy,diag,energy-diag,np.abs(np.sqrt(energy)-gtamp),pose),axis=-1),np.stack(extras,axis=2)),axis=-1)
    witnesses=read(OUT/'CPU_input_factorial_v1.json')['witnesses']
    for mi,model in enumerate(MODELS):
        with np.load(next(x['output']['path'] for x in p['own_captures'] if x['model']==model),allow_pickle=False) as z:own=z['own_state'];cr=z['field_CR']
        with np.load(next(x['output']['path'] for x in p['old_fields'] if x['model']==model),allow_pickle=False) as z:rr=z['field']
        with np.load(next(x['output']['path'] for x in worker['captures'] if x['model']==model),allow_pickle=False) as z:new=z['field'];assert z['patterns'].tolist()==list(range(1,7))
        assert np.array_equal(own[0,0,0],ref[0,0,0])
        for pi in range(6):
            assert np.array_equal(new[pi,0,0,0],rr[0,0,0]);cold_identity_checks+=rr[0,0,0].size
        for pattern in range(8):
            x=ref.copy()
            for bit,group in enumerate(p['groups']):
                if pattern&(1<<bit):
                    for c in group:np.copyto(x[...,c],own[...,c],where=(~known[...,c])[:,None,None,:])
            digest=hashlib.sha256(x.tobytes()).hexdigest()
            assert digest==next(r['sha256'] for r in witnesses if r['model']==model and r['pattern']==pattern)
            inputchecks+=x.size
            f=rr if pattern==0 else cr if pattern==7 else new[pattern-1]
            if pattern in range(1,7):
                assert np.array_equal(f[...,141:],(cr if pattern&4 else rr)[...,141:]);exprchecks+=f[...,141:].size
            for si,(w,a,b) in enumerate(SPANS):
                assert not known[w,a:b].any()
                tf=np.multiply(times[w,:,:,None,None],f[w,:,:,a:b],dtype=np.float32)
                for ri,carry in enumerate((x[w,:,:,a:b],own[w,:,:,a:b])):
                    points,metrics=evaluate(np.subtract(carry,tf,dtype=np.float32),si)
                    d=float(np.max(np.abs(points-arrays['points'][mi,ri,pattern,si])));assert d<1e-12
                    coords+=points.size;coordmax=max(coordmax,d)
                    d=float(np.max(np.abs(metrics-arrays['metrics'][mi,ri,pattern,si])));assert d<1e-8
                    metriccount+=metrics.size;metricmax=max(metricmax,d)
            assert time.monotonic()-started<240 and psutil.Process().memory_info().rss<2560<<20
        del own,cr,rr,new,x
    count=0;maxerror=0.
    def check(a,b):
        nonlocal count,maxerror
        d=abs(a-b);assert d<1e-8,(a,b,d);count+=1;maxerror=max(maxerror,d)
    rows=read(OUT/'all480_group_summaries_v1.json')['records'];assert len(rows)==480
    for r in rows:
        mi=MODELS.index(r['model']);ri=READOUTS.index(r['readout']);si=r['global_start']//10;hi=HANDS.index(r['hand']);w=r['window']
        use=np.ones((50,4),dtype=bool)
        if r['bin'].startswith('steps_'):
            _,a,b=r['bin'].split('_');use[:]=False;use[int(a)-1:int(b)]=True
        elif r['bin'].startswith('time_'):
            _,a,b=r['bin'].split('_');a,b=float(a),float(b);use=(times[w]>=a)&((times[w]<b) if b<1 else times[w]<=b)
        ww=(weights*use).ravel();mass=math.fsum(map(float,ww));check(mass,r['weight_mass'])
        for fi,field in enumerate(FIELDS):
            q=[math.fsum(float(a)*float(b) for a,b in zip(arrays['metrics'][mi,ri,s,si,:,:,hi,fi].ravel(),ww))/mass for s in range(8)]
            for s in range(8):check(q[s],r['values'][str(s)][field])
            theta={}
            # Recursive subtraction is independent of the main inclusion-exclusion summation.
            for s in (1,2,4,3,5,6,7):
                theta[s]=q[s]-q[0]-math.fsum(theta[v] for v in theta if v&s==v)
                check(theta[s],r['effects'][LABELS[s]][field])
            check(q[7]-q[0],r['total'][field]);check(math.fsum(theta.values()),q[7]-q[0])
            for bit,label in enumerate(('A','G','E')):
                for marginal in r['marginal'][label]:
                    s=marginal['other_pattern'];assert not s&(1<<bit)
                    check(q[s|(1<<bit)]-q[s],marginal['delta'][field])
    result=dict(status='PASS_FULL_FREE_GROUP_QUATERNION_AND_LEDGER_READBACK',new_neural_calls_in_audit=0,
        ledger_calls_checked=len(ledger),full_input_scalar_checks=inputchecks,expression_invariance_scalar_checks=exprchecks,
        reused_cold_same_input_field_scalar_checks=cold_identity_checks,
        world_position_scalar_checks=coords,world_position_max_m=coordmax,world_and_local_metric_checks=metriccount,
        metric_max_abs=metricmax,aggregate_arithmetic_checks=count,aggregate_max_abs=maxerror,
        numerical_scalar_checks=coords+metriccount+count,seconds=time.monotonic()-started,
        process_identities_still_running=running,parameter_updates=0,new_sampling=0,label_payload_reads=0,
        old_quality_STOP=True,queued_actions=[])
    save('independent_readback_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
