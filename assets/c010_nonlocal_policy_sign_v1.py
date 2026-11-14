"""Frozen scalar-only three-source sign question, not a new quality score."""
import math
from pathlib import Path

def require(value,message):
    if not value:raise ValueError(message)

def analyze(plan,documents):
    require(len(documents)==12 and len(plan['sources'])==3 and plan['seeds']==[1234,4321]
        and plan['tracks']==['A_nine','B_four'],'Exact frozen12 current packets')
    seed_rows=[];source_rows=[]
    for source in plan['sources']:
        values={track:[] for track in plan['tracks']}
        for seed in plan['seeds']:
            paired={}
            for track in plan['tracks']:
                name=source+'_seed_'+str(seed)+'_'+track+'.json'
                rows=[packet for path,packet in documents.items() if Path(path).name==name]
                require(len(rows)==1,'Unique current source/seed/track')
                packet=rows[0];require(packet['status']=='OFFLINE_CAPTURE_METRICS_NOT_QUALITY_PASS','Original completed metric packet')
                metric=packet['metrics'];value=metric[plan['metric_group']][plan['metric_field']]
                require(type(value) in (int,float) and math.isfinite(value) and value>=0,'Finite original nonnegative amplitude error')
                paired[track]=metric;values[track].append(float(value))
            for field in ('target_sha256','conditions_sha256','noise_sha256'):
                first,second=(paired[track][field] for track in plan['tracks'])
                require(isinstance(first,str) and len(first)==64 and first==second,'Same current target/external condition/noise '+field)
            a,b=values['A_nine'][-1],values['B_four'][-1]
            seed_rows.append(dict(source=source,seed=seed,Expose88=a,Expose99=b,B_minus_A=b-a,
                B_less_error=b<a,paired_target_external_condition_noise=True))
        a,b=(math.fsum(values[track])/2 for track in plan['tracks'])
        source_rows.append(dict(source=source,Expose88_seed_equal_mean=a,Expose99_seed_equal_mean=b,
            B_minus_A=b-a,B_less_error=b<a))
    contribution=math.fsum(row['B_minus_A'] for row in source_rows)/5
    residual=contribution-plan['fixed_existing_global_contribution']
    require(abs(residual)<=1e-12,'Original five-source equal-mean residual identity; not a quality threshold')
    return dict(status='EXISTING_NONLOCAL_POLICY_SOURCE_SIGN_IDENTITY_NOT_NEW_QUALITY',seed_pairs=seed_rows,sources=source_rows,
        all_three_source_differences_strictly_negative=all(row['B_less_error'] for row in source_rows),
        negative_source_count=sum(row['B_less_error'] for row in source_rows),source_count=3,
        negative_seed_pair_count=sum(row['B_less_error'] for row in seed_rows),seed_pair_count=6,
        fixed_original_global_mean_contribution=plan['fixed_existing_global_contribution'],
        reconstructed_original_global_mean_contribution=contribution,identity_residual=residual,
        inference_scope=plan['scope'],postspecified_discovery_not_independent_confirmation=True,
        quality_decision_unchanged='NO_QUALIFIED_RECIPE_THIS_PANEL',new_quality_score=False,
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',prior_neural_CPU_host_unknowns='PRESERVED')
