"""Saved E095 loss scalars: does averaging hide flow-time/prefix reversals?

No checkpoint, tensor, GT payload, model, loss producer, or training access.
All original eight times, two prefix strata, sources and ten fields retained.
"""
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OUT=ROOT/'logs/c010_e095_time_prefix_risk_CPU_20261102_v2'
MODELS=('e9','control','low_lr')
FOCUS=('final_loss','loss_jerk_rec')


def read(p):return json.loads(p.read_text(encoding='utf8'))


def binding(p):
    raw=p.read_bytes()
    return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def save(name,obj):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'One exclusive scalar stratification, no overwrite'
    paths=[Path(__file__),BASE/'protocol_v1.json',BASE/'fixed_risk_rows_v1.json',
           BASE/'fixed_risk_and_archived_quality_summary_v1.json',BASE/'worker_result_v1.json',BASE/'owner_result_v1.json',
           ROOT/'assets/summarize_c010_e095_fixed_risk_v1.py',
           ROOT/'logs/c010_e095_time_prefix_risk_CPU_20261102/failure_v1.json',
           ROOT/'assets/analyze_c010_e095_time_prefix_risk_v1.py']
    bound=[binding(p) for p in paths]
    OUT.mkdir()
    save('plan_v1.json',dict(status='SAVED_RISK_FLOW_TIME_PREFIX_CROSS_STRATIFICATION',inputs=bound,
        question='Does source/prefix/time averaging hide risk increases near the data endpoint or without GT prefix?',
        primary_fields=list(FOCUS),all_original_loss_fields_required=True,all8_times_and_both_prefixes_required=True,
        aggregation='Equal two seeds and windows within source, equal sources; compare original fixed endpoints only',
        comparisons=[['e9','control'],['e9','low_lr']],
        nearest_endpoint_times=[.0625,.1875],nearest_endpoint_is_descriptive_not_tuned=True,
        numerical_resolution='Reuse original absolute+relative risk resolution, not a new quality tolerance',
        CPU_wall_seconds=30,maximum_input_bytes=16<<20,maximum_output_bytes=8<<20,
        new_labels=0,new_model_calls=0,new_loss_or_quality_producer_calls=0,parameter_updates=0,
        no_time_weight_selection=True,no_new_causal_intervention=True,queued_actions=[]))
    started=time.monotonic()
    try:
        p=read(BASE/'protocol_v1.json');old=read(BASE/'fixed_risk_and_archived_quality_summary_v1.json')
        rows=read(BASE/'fixed_risk_rows_v1.json')['records']
        assert read(BASE/'owner_result_v1.json')['worker_exited']
        assert read(BASE/'worker_result_v1.json')['rows']==len(rows)==11136
        times=p['flow_times'];strata=p['prefix_strata']
        assert times==[(i+.5)/8 for i in range(8)] and strata==['no_prefix','GT20_std002']
        assert p['seeds']==[241026,241027] and p['prefix_weights']==[.2,.8]
        fields=sorted(rows[0]['losses']);assert len(fields)==10 and all(f in fields for f in FOCUS)
        lookup={};buckets=defaultdict(list)
        for row in rows:
            assert time.monotonic()-started<30
            split=row['split'];indices=p['train_indices' if split=='train' else 'development_indices']
            nw=4 if split=='train' else 20
            assert row['model'] in MODELS and row['stratum'] in strata and row['flow_time'] in times and row['seed'] in p['seeds']
            assert row['cache_index'] in indices and row['source_axis']==indices.index(row['cache_index'])//nw
            assert sorted(row['losses'])==fields and all(math.isfinite(v) and v>=0 for v in row['losses'].values())
            ident=(split,row['cache_index'],row['stratum'],row['seed'],row['flow_time'])
            assert (row['model'],ident) not in lookup;lookup[row['model'],ident]=row['losses']
            buckets[row['model'],split,row['source_axis'],row['stratum'],row['flow_time']].append(row['losses'])
        assert len(lookup)==11136
        identities={i for m,i in lookup}
        assert all(all((m,i) in lookup for m in MODELS) for i in identities)
        mean=lambda v:math.fsum(v)/len(v)
        cells={}
        for key,values in buckets.items():
            assert len(values)==(8 if key[1]=='train' else 40)
            cells[key]={f:mean([r[f] for r in values]) for f in fields}
        assert len(cells)==432
        def direction(a,b):
            epsilon=p['risk_direction_absolute_resolution']+p['risk_direction_relative_resolution']*abs(a)
            return 'DOWN' if b-a < -epsilon else 'UP' if b-a > epsilon else 'WITHIN_NUMERICAL_RESOLUTION'
        compare=lambda a,b:dict(baseline=a,candidate_value=b,delta=b-a,percent_change=100*(b-a)/a if a else None,direction=direction(a,b))
        source_rows=[];pooled=[];summaries=[];reconstruction_checks=0
        for split,ns in [('train',4),('development',5)]:
            for candidate in MODELS[1:]:
                for stratum in strata:
                    for tau in times:
                        for field in fields:
                            per=[]
                            for source in range(ns):
                                a=cells['e9',split,source,stratum,tau][field]
                                b=cells[candidate,split,source,stratum,tau][field]
                                row=dict(split=split,candidate=candidate,source_axis=source,stratum=stratum,flow_time=tau,field=field,**compare(a,b))
                                source_rows.append(row);per.append(row)
                            pooled.append(dict(split=split,candidate=candidate,stratum=stratum,flow_time=tau,field=field,
                                **compare(mean([r['baseline'] for r in per]),mean([r['candidate_value'] for r in per])),
                                source_directions={d:sum(r['direction']==d for r in per) for d in ('DOWN','UP','WITHIN_NUMERICAL_RESOLUTION')}))
                for field in fields:
                    selected=[r for r in pooled if r['split']==split and r['candidate']==candidate and r['field']==field]
                    assert len(selected)==16
                    summaries.append(dict(split=split,candidate=candidate,field=field,
                        pooled_time_prefix_directions={d:sum(r['direction']==d for r in selected) for d in ('DOWN','UP','WITHIN_NUMERICAL_RESOLUTION')},
                        percent_change_min=min(r['percent_change'] for r in selected),percent_change_max=max(r['percent_change'] for r in selected),
                        nearest_endpoint_no_prefix=[r for r in selected if r['stratum']=='no_prefix' and r['flow_time'] in times[:2]],
                        source_cell_directions={d:sum(r['direction']==d for r in source_rows if r['split']==split and r['candidate']==candidate and r['field']==field) for d in ('DOWN','UP','WITHIN_NUMERICAL_RESOLUTION')}))
            # Reconstruct original source/prefix and weighted summaries, not a loss recomputation.
            for model in MODELS:
                for source in range(ns):
                    original=old['risk'][model][split]['sources'][source]
                    for field in fields:
                        values={s:mean([cells[model,split,source,s,t][field] for t in times]) for s in strata}
                        for s in strata:
                            assert math.isclose(values[s],original['strata'][s][field],rel_tol=1e-13,abs_tol=1e-13);reconstruction_checks+=1
                        combined=.2*values[strata[0]]+.8*values[strata[1]]
                        assert math.isclose(combined,original['weighted_original_risk'][field],rel_tol=1e-13,abs_tol=1e-13);reconstruction_checks+=1
        assert len(source_rows)==2880 and len(pooled)==640 and len(summaries)==40 and reconstruction_checks==810
        assert all(binding(Path(b['path']))==b for b in bound)
        result=dict(status='SAVED_E095_TIME_PREFIX_RISK_STRATIFICATION_COMPLETE',
            row_count=11136,source_cells=source_rows,pooled_cells=pooled,summary=summaries,
            focus_summary=[r for r in summaries if r['field'] in FOCUS],original_summary_reconstruction_checks=reconstruction_checks,
            meaning='Fixed eval reconstruction errors, not actual generated self-jerk, actual-path effects, arm-only loss, training convergence or naturalness',
            no_arm_only_diagnosis='Original gesture jerk scalar pools gesture channels; saved scalars cannot resolve arm/finger contributions',
            nearest_data_endpoint_unmeasured_below=times[0],not_a_new_independent_sample=True,
            new_labels=0,new_model_calls=0,new_loss_or_quality_producer_calls=0,parameter_updates=0,
            seconds=time.monotonic()-started,queued_actions=[])
        save('result_v1.json',result)
        assert sum(q.stat().st_size for q in OUT.iterdir())<8<<20
        print(json.dumps(dict(focus_summary=result['focus_summary'],seconds=result['seconds']),ensure_ascii=False))
    except Exception as exc:
        save('failure_v1.json',dict(status='STOP',error=repr(exc),new_model_calls=0,parameter_updates=0,queued_actions=[]));raise


if __name__=='__main__':main()
