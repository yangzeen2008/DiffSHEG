"""Aggregate saved region measurements, retain all sources and time strata."""
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_regional_jerk_20261102'
FIELDS=('paired_error_energy','prediction_self_energy','target_self_energy','cross_alignment',
        'original_weighted_regional_loss','contribution_to_original_loss','original_full_jerk_loss')


def read(p):return json.loads(p.read_text(encoding='utf8'))


def main():
    p=read(OUT/'protocol_v1.json');owner=read(OUT/'owner_result_v1.json');w=read(OUT/'worker_result_v1.json')
    assert owner['exit_code']==0 and owner['worker_tree_exited'] and w['model_calls']==192
    rows=read(OUT/'regional_rows_v1.json')['records'];assert len(rows)==11520
    means=lambda values:math.fsum(values)/len(values)
    data=defaultdict(list);seen=set()
    for r in rows:
        ident=tuple(r[k] for k in ('model','cache_index','stratum','seed','flow_time','region'))
        assert ident not in seen;seen.add(ident)
        key=tuple(r[k] for k in ('model','source_axis','stratum','flow_time','region'))
        data[key].append(r)
    assert len(data)==1440 and all(len(v)==8 for v in data.values())
    cells={key:{f:means([r[f] for r in values]) for f in FIELDS} for key,values in data.items()}
    source_values={}
    for m in ('e9','control','low_lr'):
        for s in range(5):
            for region in ('gesture','arms','left_arm','right_arm','fingers','torso_neck'):
                strata={st:{f:means([cells[m,s,st,t,region][f] for t in p['flow_times']]) for f in FIELDS} for st in p['prefix_strata']}
                source_values[m,s,region]={f:.2*strata['no_prefix'][f]+.8*strata['GT20_std002'][f] for f in FIELDS}
    def compare(a,b):
        out={f:dict(baseline=a[f],candidate=b[f],delta=b[f]-a[f],percent_change=100*(b[f]-a[f])/a[f] if a[f] else None) for f in FIELDS}
        for tag,v in (('baseline',a),('candidate',b)):
            out[tag+'_self_to_target_RMS']=math.sqrt(v['prediction_self_energy']/v['target_self_energy']) if v['target_self_energy'] else None
        assert math.isclose(a['target_self_energy'],b['target_self_energy'],rel_tol=1e-12,abs_tol=1e-12)
        for v in (a,b):assert math.isclose(v['paired_error_energy'],v['prediction_self_energy']+v['target_self_energy']-2*v['cross_alignment'],rel_tol=3e-6,abs_tol=3e-7)
        return out
    source=[];pooled=[];time_cells=[]
    for candidate in ('control','low_lr'):
        for region in ('gesture','arms','left_arm','right_arm','fingers','torso_neck'):
            for s in range(5):
                source.append(dict(candidate=candidate,region=region,source_axis=s,readouts=compare(source_values['e9',s,region],source_values[candidate,s,region])))
            avg=lambda m:{f:means([source_values[m,s,region][f] for s in range(5)]) for f in FIELDS}
            pooled.append(dict(candidate=candidate,region=region,readouts=compare(avg('e9'),avg(candidate))))
            for st in p['prefix_strata']:
                for t in p['flow_times']:
                    a={f:means([cells['e9',s,st,t,region][f] for s in range(5)]) for f in FIELDS}
                    b={f:means([cells[candidate,s,st,t,region][f] for s in range(5)]) for f in FIELDS}
                    time_cells.append(dict(candidate=candidate,region=region,stratum=st,flow_time=t,readouts=compare(a,b)))
    result=dict(status='REGIONAL_ERROR_AND_SELF_ENERGY_PAIRED_READOUT_COMPLETE_NOT_CAUSAL_REPAIR',
        sources=source,pooled=pooled,time_prefix_cells=time_cells,original_fingerprint_max_difference=w['old_scalar_fingerprint_max_difference'],
        source_count=5,windows_per_source=4,models=3,predictions=1920,regions=6,
        aggregation='equal windows/noises/times within source, original .2/.8 prefix mixture, equal sources; square roots only after energy pooling',
        time_support='34-frame GT bridges and original future/temporal weights, including lookahead; not unique60 committed rollout',
        stronger_self_dynamics_not_automatically_worse=True,no_new_quality_or_training_admission=True,
        new_model_calls=0,parameter_updates=0,queued_actions=[])
    with (OUT/'regional_summary_v1.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
    compact=[]
    for r in pooled:
        q=r['readouts'];compact.append(dict(candidate=r['candidate'],region=r['region'],
            error_energy_percent=q['paired_error_energy']['percent_change'],self_energy_percent=q['prediction_self_energy']['percent_change'],
            original_weighted_loss_percent=q['original_weighted_regional_loss']['percent_change'],
            self_to_target_RMS_before=q['baseline_self_to_target_RMS'],self_to_target_RMS_after=q['candidate_self_to_target_RMS']))
    print(json.dumps(dict(pooled=compact,arm_sources=[r for r in source if r['region']=='arms']),ensure_ascii=False))


if __name__=='__main__':main()
