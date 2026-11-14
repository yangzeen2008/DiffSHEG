"""Independent saved output-route reconstruction and scalar readback."""
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_e095_free_groups_20261102'
OUT=ROOT/'logs/c010_e095_output_paths_CPU_20261102'
MODELS=('control','low_lr');CONTEXTS=(0,2,4,6);HANDS=('LeftHand','RightHand')
SPANS=((0,0,10),(0,10,20),(0,20,30),(1,20,30),(2,20,30),(3,20,30))
FIELDS=('pair_energy_cm2','diagonal_energy_cm2','cross_energy_cm2','amplitude_absolute_GT_error_cm','position_MSE_cm2',
        'local_arm_pair_RMS_rad','local_arm_jerk_energy_rad2_per_frame6')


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
    save('audit_plan_v1.json',dict(status='FROZEN_BEFORE_INDEPENDENT_OUTPUT_ROUTE_READBACK',
        inputs=[bind(Path(__file__))]+[bind(OUT/n) for n in ('plan_v1.json','output_route_arrays_v1.npz','all960_output_route_summaries_v1.json','output_route_result_v1.json')],
        method='Independent parent-graph grouping; swap output coordinates in FP32 predictions instead of fields; prior own quaternion FK/log implementation, unique unordered pair geometry; math.fsum',
        limits=dict(CPU_seconds=240,RSS_bytes=2560<<20,coordinate_tolerance_m=1e-12,metric_absolute_tolerance=1e-8),
        new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0))
    import numpy as np
    import psutil
    from analyze_c010_e095_output_paths_v1 import evaluator
    plan=read(OUT/'plan_v1.json')
    for b in plan['inputs']:assert bind(b['path'])==b
    geometry=read(ROOT/'logs/c010_e095_world_path_CPU_20261102/geometry_definition_v1.json');source=geometry['source']
    def strict_ancestors(n):
        found=set();n=source['nodes'][n]['parent']
        while n>=0:found.add(n);n=source['nodes'][n]['parent']
        return found
    ancestor_sets=[strict_ancestors(path[-1]) for path in geometry['hand_paths']]
    shared=sorted(3*j+c for j,n in enumerate(source['joint_nodes']) if all(n in a for a in ancestor_sets) for c in range(3))
    names={'LShoulder','LArm','LArm1','LHand','RShoulder','RArm','RArm1','RHand'}
    arms=sorted(3*j+c for j,n in enumerate(geometry['joint_names']) if n in names for c in range(3))
    rest=sorted(set(range(192))-set(arms)-set(shared))
    assert dict(arms=arms,shared=shared,rest=rest)==plan['output_groups']
    p=read(SOURCE/'protocol_v1.json');worker=read(SOURCE/'worker_result_v1.json')
    assert read(SOURCE/'owner_result_v1.json')['worker_tree_exited']
    with np.load(p['trace']['path'],allow_pickle=False) as z:times=z['model_times'][0];grid=z['solver_grid'];known=z['history_mask']
    with np.load(OUT/'output_route_arrays_v1.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load(SOURCE/'group_readout_arrays_v1.npz',allow_pickle=False) as z:
        old=z['metrics'][:,1];target=z['target_positions']
    assert np.array_equal(target,arrays['target_positions']) and np.array_equal(times,arrays['times'])
    weights=np.asarray([[(float(grid[k])-float(grid[k+1]))*j/6 for j in (1,2,2,1)] for k in range(50)])
    assert np.array_equal(weights,arrays['weights'])
    measure=evaluator('quaternion',target)
    coords=metriccount=reused=0;coordmax=metricmax=0.
    for mi,model in enumerate(MODELS):
        with np.load(next(c['output']['path'] for c in p['own_captures'] if c['model']==model),allow_pickle=False) as z:own=z['own_state'];cr=z['field_CR']
        with np.load(next(c['output']['path'] for c in p['old_fields'] if c['model']==model),allow_pickle=False) as z:rr=z['field']
        with np.load(next(c['output']['path'] for c in worker['captures'] if c['model']==model),allow_pickle=False) as z:new=z['field']
        field=lambda pattern:rr if pattern==0 else cr if pattern==7 else new[pattern-1]
        for ci,context in enumerate(CONTEXTS):
            assert np.array_equal(arrays['baseline_metrics'][mi,ci],old[mi,context])
            assert np.array_equal(arrays['full_metrics'][mi,ci],old[mi,context|1])
            reused+=2*old[mi,context].size
            for si,(w,a,b) in enumerate(SPANS):
                assert not known[w,a:b].any()
                lo=np.subtract(own[w,:,:,a:b],np.multiply(times[w,:,:,None,None],field(context)[w,:,:,a:b],dtype=np.float32),dtype=np.float32)
                hi=np.subtract(own[w,:,:,a:b],np.multiply(times[w,:,:,None,None],field(context|1)[w,:,:,a:b],dtype=np.float32),dtype=np.float32)
                for vi,group in enumerate((arms,shared,arms+shared)):
                    pred=lo.copy()
                    for coordinate in group:pred[...,coordinate]=hi[...,coordinate]
                    pp,qq=measure(pred,si)
                    d=float(np.max(np.abs(pp-arrays['points'][mi,ci,vi,si])));assert d<1e-12
                    coords+=pp.size;coordmax=max(coordmax,d)
                    d=float(np.max(np.abs(qq-arrays['metrics'][mi,ci,vi,si])));assert d<1e-8
                    metriccount+=qq.size;metricmax=max(metricmax,d)
                assert time.monotonic()-started<240 and psutil.Process().memory_info().rss<2560<<20
            assert np.array_equal(arrays['metrics'][mi,ci,0,...,5:],arrays['metrics'][mi,ci,2,...,5:])
            assert np.array_equal(arrays['metrics'][mi,ci,1,...,5:],arrays['baseline_metrics'][mi,ci,...,5:])
        del own,cr,rr,new
    previous={(r['model'],r['global_start'],r['hand'],r['bin']):r for r in read(SOURCE/'all480_group_summaries_v1.json')['records'] if r['readout']=='fixed_own_carry'}
    count=0;maxerror=0.
    def check(a,b):
        nonlocal count,maxerror
        d=abs(a-b);assert d<1e-8,(a,b,d);count+=1;maxerror=max(maxerror,d)
    rows=read(OUT/'all960_output_route_summaries_v1.json')['records'];assert len(rows)==960
    for r in rows:
        mi=MODELS.index(r['model']);ci=CONTEXTS.index(r['context']);si=r['global_start']//10;hi=HANDS.index(r['hand']);w=r['window']
        use=np.ones((50,4),dtype=bool)
        if r['bin'].startswith('steps_'):
            _,a,b=r['bin'].split('_');use[:]=False;use[int(a)-1:int(b)]=True
        elif r['bin'].startswith('time_'):
            _,a,b=r['bin'].split('_');a,b=float(a),float(b);use=(times[w]>=a)&((times[w]<b) if b<1 else times[w]<=b)
        ww=(weights*use).ravel();mass=math.fsum(map(float,ww));check(mass,r['weight_mass'])
        oldrow=previous[r['model'],r['global_start'],r['hand'],r['bin']]
        oldmarginal=next(m for m in oldrow['marginal']['A'] if m['other_pattern']==r['context'])
        for fi,f in enumerate(FIELDS):
            average=lambda x:math.fsum(float(a)*float(b) for a,b in zip(x.ravel(),ww))/mass
            q0=average(arrays['baseline_metrics'][mi,ci,si,:,:,hi,fi]);q1=average(arrays['full_metrics'][mi,ci,si,:,:,hi,fi])
            qa,qs,qb=[average(arrays['metrics'][mi,ci,vi,si,:,:,hi,fi]) for vi in range(3)]
            for name,v in dict(base=q0,full=q1,arm=qa,shared=qs,both=qb).items():check(v,r['values'][name][f])
            terms=dict(arm=qa-q0,shared=qs-q0,interaction=qb-qa-qs+q0,rest=q1-qb,total=q1-q0,
                arm_given_shared=qb-qs,shared_given_arm=qb-qa)
            for name,v in terms.items():check(v,r['contrasts'][name][f])
            check(math.fsum(terms[k] for k in ('arm','shared','interaction','rest')),terms['total'])
            check(terms['total'],oldmarginal['delta'][f])
    result=dict(status='PASS_INDEPENDENT_OUTPUT_ROUTE_READBACK',world_position_scalar_checks=coords,coordinate_max_m=coordmax,
        world_local_metric_scalar_checks=metriccount,metric_max_abs=metricmax,reused_endpoint_metric_scalars=reused,
        aggregate_and_old_marginal_checks=count,aggregate_max_abs=maxerror,numerical_scalar_checks=coords+metriccount+reused+count,
        seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,parameter_updates=0,label_payload_reads=0,
        new_metric_producer_calls=0,old_quality_STOP=True,queued_actions=[])
    save('independent_readback_v1.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
