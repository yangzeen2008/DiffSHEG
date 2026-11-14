"""Independent Decimal aggregation of saved regional and phase measurements."""
import json
import math
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_regional_jerk_20261102'
FIELDS=('paired_error_energy','prediction_self_energy','target_self_energy','cross_alignment')


def read(name):return json.loads((OUT/name).read_text('utf8'),parse_float=Decimal)


def main():
    checks=0;maxgap=0.
    def verify(a,b):
        nonlocal checks,maxgap
        a=float(a);b=float(b);checks+=1;maxgap=max(maxgap,abs(a-b))
        assert math.isclose(a,b,rel_tol=4e-12,abs_tol=2e-11),(a,b)
    avg=lambda v:sum(v,Decimal(0))/Decimal(len(v))
    def group(rows,keys,fields):
        groups=defaultdict(list)
        for r in rows:groups[tuple(r[k] for k in keys)].append(r)
        return {k:{f:avg([r[f] for r in v]) for f in fields} for k,v in groups.items()}
    def comparison(r,a,b,fields):
        for f in fields:
            q=r['readouts'][f]
            for name,value in [('baseline',a[f]),('candidate',b[f]),('delta',b[f]-a[f])]:verify(q[name],value)
            if a[f]:verify(q['percent_change'],100*(b[f]-a[f])/a[f])
            else:assert q['percent_change'] is None
    with localcontext() as ctx:
        ctx.prec=48
        p=read('protocol_v1.json');s=read('regional_summary_v1.json');rows=read('regional_rows_v1.json')['records']
        fields=FIELDS+('original_weighted_regional_loss','contribution_to_original_loss','original_full_jerk_loss')
        cells=group(rows,('model','source_axis','stratum','flow_time','region'),fields)
        source={}
        for m,source_id,st,t,region in cells:
            k=(m,source_id,region)
            if k not in source:
                source[k]={f:sum(Decimal(str(p['prefix_weights'][i]))*avg([cells[m,source_id,ss,tt,region][f] for tt in p['flow_times']])
                    for i,ss in enumerate(p['prefix_strata'])) for f in fields}
        for r in s['sources']:comparison(r,source['e9',r['source_axis'],r['region']],source[r['candidate'],r['source_axis'],r['region']],fields)
        for r in s['pooled']:
            average=lambda m:{f:avg([source[m,i,r['region']][f] for i in range(5)]) for f in fields}
            comparison(r,average('e9'),average(r['candidate']),fields)
        for r in s['time_prefix_cells']:
            average=lambda m:{f:avg([cells[m,i,r['stratum'],r['flow_time'],r['region']][f] for i in range(5)]) for f in fields}
            comparison(r,average('e9'),average(r['candidate']),fields)
        for tag,rowname,resultname,source_key,phase_key in (
            ('alignment','saved_path_alignment_rows_v1.json','saved_path_alignment_result_v1.json','source_axis','scope'),
            ('phase','phase_rows_v1.json','phase_result_v1.json','source','phase')):
            data=read(rowname)['records'];result=read(resultname)
            window_key='window_axis' if tag=='alignment' else 'window'
            c=group(data,('model',source_key,window_key,'path',phase_key,'region'),FIELDS)
            source={}
            for m,ss,ww,path,phase,region in c:
                k=(m,ss,path,phase,region)
                if k not in source:
                    windows=range(4) if tag=='alignment' else ((0,) if phase=='cold_committed' else (1,2,3))
                    source[k]={f:avg([c[m,ss,i,path,phase,region][f] for i in windows]) for f in FIELDS}
            for r in result['sources']:
                k=(r[source_key],r['path'],r[phase_key],r['region'])
                comparison(r,source[('e9',)+k],source[(r['candidate'],)+k],FIELDS)
            for r in result['pooled']:
                average=lambda m:{f:avg([source[m,i,r['path'],r[phase_key],r['region']][f] for i in range(5)]) for f in FIELDS}
                comparison(r,average('e9'),average(r['candidate']),FIELDS)
    # Audit exact model-call ledger and closed process identities, no PID-only inference.
    import psutil
    calls=[json.loads(x) for x in (OUT/'model_calls_v1.jsonl').read_text('utf8').splitlines()]
    assert [r['call'] for r in calls]==list(range(1,193))
    assert {m:sum(r['model']==m for r in calls) for m in ('e9','control','low_lr')}=={'e9':64,'control':64,'low_lr':64}
    owner=read('owner_result_v1.json');worker=read('worker_result_v1.json')
    assert owner['worker_tree_exited'] and not owner['remaining_pids'] and owner['exit_code']==0
    running=[]
    for pid,creation in owner['observed_processes'].items():
        try:
            proc=psutil.Process(int(pid))
            if abs(proc.create_time()-float(creation))<.001 and proc.is_running():running.append(pid)
        except psutil.NoSuchProcess:pass
    assert not running
    assert worker['optimizer_updates']==worker['backward_calls']==worker['RK4_calls']==0
    assert len(worker['models'])==3 and all(m['frozen'] for m in worker['models'])
    result=dict(status='PASS',Decimal_scalar_comparisons=checks,maximum_aggregation_absolute_gap=maxgap,
        model_calls=192,calls_per_checkpoint=64,predictions=1920,region_rows=11520,
        process_identities_still_running=running,parameter_updates=0,new_model_calls=0,queued_actions=[])
    with (OUT/'independent_aggregation_and_closure_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
