"""Read new fixed-risk scalars and reuse old quality summaries; no rescoring."""
from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OLD=ROOT/'bvh_output/root_motion_validation/principal_v5_temporalA/late_lr_pair_v1'


def read(path): return json.loads(Path(path).read_text('utf8'))
def require(ok,message):
    if not ok: raise ValueError(message)
def save(name,value):
    with (OUT/name).open('x',encoding='utf8') as stream: json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
def mean(values): return math.fsum(values)/len(values)


def main():
    p=read(OUT/'protocol_v1.json'); runtime=read(OUT/'worker_result_v1.json'); owner=read(OUT/'owner_result_v1.json')
    require(owner['status']=='COMPLETE_ZERO_UPDATE_FIXED_RISK' and owner['worker_exited'],'Completed isolated worker required')
    require(runtime['actual_model_calls']==768 and runtime['rows']==11136,'Complete measured coverage')
    rows=read(OUT/'fixed_risk_rows_v1.json')['records']
    seen=set(); cells=defaultdict(list); paired=defaultdict(dict)
    models=('e9','control','low_lr')
    for r in rows:
        require(r['model'] in models and r['split'] in ('train','development'),'Fixed cases only')
        identity=(r['split'],r['cache_index'],r['stratum'],r['seed'],r['flow_time'])
        key=(r['model'],*identity)
        require(key not in seen,'Duplicate risk row'); seen.add(key)
        require(r['stratum'] in p['prefix_strata'] and r['seed'] in p['seeds'] and r['flow_time'] in p['flow_times'],'Frozen probe cell')
        expected=p['train_indices'] if r['split']=='train' else p['development_indices']
        require(r['cache_index'] in expected and r['source_axis']==expected.index(r['cache_index'])//(4 if r['split']=='train' else 20),'Source/window support')
        paired[identity][r['model']]=r['losses']
        for field,value in r['losses'].items():
            require(math.isfinite(value) and value>=0,'Finite original loss')
            cells[(r['model'],r['split'],r['source_axis'],r['stratum'],field)].append(value)
    require(len(rows)==11136 and all(set(v)==set(models) for v in paired.values()),'All matched endpoint rows')
    fields=sorted(rows[0]['losses'])
    require(all(sorted(r['losses'])==fields for r in rows),'Same original loss terms')
    result={}
    for model in models:
        result[model]={}
        for split,n_sources,n_windows in (('train',4,4),('development',5,20)):
            per_source=[]
            for source in range(n_sources):
                strata={}
                for stratum in p['prefix_strata']:
                    for field in fields:
                        require(len(cells[(model,split,source,stratum,field)])==n_windows*16,'All times/noises/windows per source')
                    strata[stratum]={field:mean(cells[(model,split,source,stratum,field)]) for field in fields}
                combined={f:.2*strata['no_prefix'][f]+.8*strata['GT20_std002'][f] for f in fields}
                per_source.append(dict(source_axis=source,strata=strata,weighted_original_risk=combined))
            result[model][split]=dict(sources=per_source,
                mean_weighted_original_risk={f:mean([s['weighted_original_risk'][f] for s in per_source]) for f in fields},
                mean_by_stratum={s:{f:mean([v['strata'][s][f] for v in per_source]) for f in fields} for s in p['prefix_strata']})
    def direction(a,b):
        epsilon=p['risk_direction_absolute_resolution']+p['risk_direction_relative_resolution']*abs(a)
        return 'DOWN' if b-a < -epsilon else 'UP' if b-a > epsilon else 'WITHIN_NUMERICAL_RESOLUTION'
    comparisons=[]
    for baseline,candidate in (('e9','control'),('e9','low_lr'),('control','low_lr')):
        comparison=dict(baseline=baseline,candidate=candidate,splits={})
        for split in ('train','development'):
            a,b=[result[m][split] for m in (baseline,candidate)]
            terms={}
            for field in fields:
                directions=[direction(x['weighted_original_risk'][field],y['weighted_original_risk'][field]) for x,y in zip(a['sources'],b['sources'])]
                av,bv=a['mean_weighted_original_risk'][field],b['mean_weighted_original_risk'][field]
                terms[field]=dict(baseline=av,candidate=bv,relative_change_percent=100*(bv-av)/av if av else None,
                    source_directions=directions,all_sources_decline=all(x=='DOWN' for x in directions),
                    mean_by_stratum_relative_change_percent={s:100*(b['mean_by_stratum'][s][field]-a['mean_by_stratum'][s][field])/a['mean_by_stratum'][s][field] if a['mean_by_stratum'][s][field] else None for s in p['prefix_strata']})
            total=terms['final_loss']
            opposite=[f for f in fields if f!='final_loss' and terms[f]['relative_change_percent'] is not None
                      and terms[f]['relative_change_percent']>p['risk_direction_relative_resolution']*100]
            comparison['splits'][split]=dict(terms=terms,total_risk_all_sources_decline=total['all_sources_decline'],
                                             mean_component_increases=opposite)
        train=comparison['splits']['train']; dev=comparison['splits']['development']
        if train['total_risk_all_sources_decline'] and dev['total_risk_all_sources_decline']:
            label='FIXED_TRAIN_AND_DEVELOPMENT_TOTAL_RISK_DECLINE'
        elif train['total_risk_all_sources_decline']:
            label='TRAIN_DECLINE_WITH_MIXED_DEVELOPMENT_RISK'
        else:
            label='MIXED_OR_INCONCLUSIVE_FIXED_RISK'
        comparison['risk_observation']=label
        comparison['has_component_tradeoffs']=bool(train['mean_component_increases'] or dev['mean_component_increases'])
        comparisons.append(comparison)
    old=read(OLD/'summary.json')
    # These are already reported physical scores. Copy and expose the tradeoff;
    # do not produce new motion scores, a naturalness label, or a composite gate.
    quality={model:old['models'][model]['rolling'] for model in models}
    summary=dict(status='FIXED_RISK_AND_ARCHIVED_QUALITY_READY_FOR_INTERPRETATION',
        scope='Same E9 parent, unchanged objective, two existing E14 continuations; current-cache-bound fixed eval risk',
        aggregation='Equal windows within source, equal8 flow times/equal2 noise seeds, .2/.8 prefix strata, equal sources. No independent-sample inference.',
        risk=result,comparisons=comparisons,archived_quality=quality,
        archived_quality_binding=dict(path=str(OLD/'summary.json'),sha256=hashlib.sha256((OLD/'summary.json').read_bytes()).hexdigest()),
        input_historical_missing_fields_exactness=False, training_expectation_or_convergence_proven=False,
        unique_causal_root_identified=False,perceptual_quality_proven=False,new_quality_scores=0,
        model_calls_this_successful_measurement=768,model_calls_prior_stopped_attempt=1,total_actual_model_calls_all_attempts=769,
        optimizer_updates=0,backward_calls=0,queued_actions=[])
    save('fixed_risk_and_archived_quality_summary_v1.json',summary)
    compact={m:{s:result[m][s]['mean_weighted_original_risk']['final_loss'] for s in ('train','development')} for m in models}
    print(json.dumps(dict(risk_means=compact,comparisons=[dict(baseline=c['baseline'],candidate=c['candidate'],observation=c['risk_observation'],component_tradeoffs=c['has_component_tradeoffs'],train_percent=c['splits']['train']['terms']['final_loss']['relative_change_percent'],development_percent=c['splits']['development']['terms']['final_loss']['relative_change_percent']) for c in comparisons]),indent=2))


if __name__=='__main__': main()
