"""Completed scalar JSON analysis only; no arrays, physical functions or Q."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
ALIASES={'EE':'D00','AA':'D11','AE':'D10','EA':'D01'}
def read(p):return json.loads(p.read_text('utf-8-sig'))
def mean(v):
    v=list(v);assert v;return math.fsum(v)/len(v)

def main():
    start=time.monotonic();out=P/'analysis';out.mkdir(exist_ok=False)
    state=read(P/'launch_state.json');result=read(P/'result.json');plan=read(P/'plan.json')
    assert state['status']=='COMPLETE_CURRENT_FOUR_CORNER_SIGNED_SUPPORT_READBACK_V2'
    for b in state['readback_bindings']:
        raw=Path(b['local']).read_bytes();assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    rows=[];direct=[];packets=[]
    for b in result['packets']:
        q=P/'packets'/Path(b['path']).name;raw=q.read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
        packet=json.loads(raw);packets.append(packet)
        assert len(packet['rows'])==56
        for x in packet['rows']:
            assert x['signed_error']==x['prediction']-x['target'] and abs(x['signed_error'])==x['absolute_error']==x['original_absolute_error']
            rows.append(dict(case_id=packet['case_id'],source=x['clip'],seed=x['seed'],track=packet['track'],alias=packet['alias'],
                original_track=x.get('original_track',x['track']),span=x['span'],start=x['start'],stop=x['stop'],kind=x['kind'],group=x['group'],
                prediction=x['prediction'],target=x['target'],signed_error=x['signed_error'],absolute_error=x['absolute_error'],
                deficit=max(-x['signed_error'],0),excess=max(x['signed_error'],0),new_measurement=packet['new_physical_case']))
        direct.extend(dict(case_id=packet['case_id'],track=packet['track'],**c)for c in packet['direct_pair_identity_controls'])
    assert len(rows)==2240 and sum(x['new_measurement']for x in rows)==1680 and len(direct)==300
    targets={}
    for x in rows:
        key=x['case_id'],x['span'],x['start'],x['stop'],x['kind'],x['group']
        targets.setdefault(key,[]).append(x['target'])
    assert len(targets)==560 and all(len(v)==4 and len(set(v))==1 for v in targets.values())
    def save(name,value):
        with (out/name).open('x',encoding='utf-8')as f:json.dump(value,f,indent=2,allow_nan=False)
    def table(name,values):
        with (out/name).open('x',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    table('all_2240_current_signed_amplitudes.csv',rows);table('all_300_new_direct_pair_identity_controls.csv',direct)
    partitions=[];group_keys=sorted({(x['kind'],x['group'])for x in rows})
    for packet in packets:
        case=packet['case_id'];track=packet['track']
        for kind,group in group_keys:
            matching=[x for x in rows if x['case_id']==case and x['track']==track and x['kind']==kind and x['group']==group]
            f=next(x for x in matching if x['span']=='full');blocks=[x for x in matching if x['span']=='block'];assert len(blocks)==6
            values={}
            for label in ('prediction','target'):
                full=f[label]**2;within=mean(x[label]**2 for x in blocks)
                cross=(6*full-within)/5 if kind=='gesture_pairwise_rms_radians'else full-within
                values.update({label+'_full_squared':full,label+'_within_block_mean_squared':within,label+'_cross_or_between_squared':cross})
            partitions.append(dict(case_id=case,source=f['source'],seed=f['seed'],track=track,alias=ALIASES[track],kind=kind,group=group,
                partition='ordered_SO3_within_cross_frame_pairs'if kind=='gesture_pairwise_rms_radians'else'euclidean_coefficient_variance',
                direct_new_pair_control=packet['new_physical_case']and kind=='gesture_pairwise_rms_radians',
                original_full_absolute_error=f['absolute_error'],**values))
    assert len(partitions)==320;table('all_320_case_group_support_partitions.csv',partitions)
    summaries=[]
    for track in ALIASES:
        for kind,group in group_keys:
            full=[x for x in rows if x['track']==track and x['kind']==kind and x['group']==group and x['span']=='full']
            blocks=[x for x in rows if x['track']==track and x['kind']==kind and x['group']==group and x['span']=='block']
            assert len(full)==10 and len(blocks)==60
            summaries.append(dict(track=track,alias=ALIASES[track],kind=kind,group=group,
                target_mean=mean(x['target']for x in full),prediction_mean=mean(x['prediction']for x in full),
                signed_error_mean=mean(x['signed_error']for x in full),absolute_error_mean=mean(x['absolute_error']for x in full),
                deficit_mean=mean(x['deficit']for x in full),excess_mean=mean(x['excess']for x in full),
                full_under=sum(x['signed_error']<0 for x in full),full_over=sum(x['signed_error']>0 for x in full),
                block_under=sum(x['signed_error']<0 for x in blocks),block_over=sum(x['signed_error']>0 for x in blocks),
                mixed_block_cases=sum(any(x['signed_error']<0 for x in blocks if x['case_id']==f['case_id'])and any(x['signed_error']>0 for x in blocks if x['case_id']==f['case_id'])for f in full)))
    table('all_32_full_group_summaries.csv',summaries)
    percase={}
    for packet in packets:
        chosen=[x for x in rows if x['case_id']==packet['case_id']and x['track']==packet['track']and x['group']=='left_arm'and x['span']=='block'and x['stop']<=30]
        assert len(chosen)==3
        percase[packet['case_id'],packet['track']]=dict(U=mean(x['deficit']for x in chosen),O=mean(x['excess']for x in chosen),J=mean(x['absolute_error']for x in chosen),
            source=chosen[0]['source'],seed=chosen[0]['seed'])
    sources=sorted({x['source']for x in rows});source_rows=[];source_values=[]
    expected=read(ROOT/'logs/c010_shared_audio_receiver_CPU_20261109_v1/evidence/quality_decision/causal_contrasts.json')
    for source in sources:
        means={track:{field:mean(v[field]for (case,k),v in percase.items()if k==track and v['source']==source)for field in ('U','O','J')}for track in ALIASES}
        for track,v in means.items():
            assert math.isclose(v['U']+v['O'],v['J'],abs_tol=1e-15,rel_tol=1e-15)
            source_values.append(dict(source=source,track=track,alias=ALIASES[track],**v))
        du=means['AE']['U']-means['EE']['U'];do=means['AE']['O']-means['EE']['O'];dj=means['AE']['J']-means['EE']['J']
        assert math.isclose(dj,expected['sources'][source]['P'],abs_tol=1e-15,rel_tol=1e-15)
        conditional=source in plan['hypothesis']['conditioned_on_known_positive_P_sources']
        source_rows.append(dict(source=source,delta_U=du,delta_O=do,original_delta_J=dj,
            identity_residual=du+do-dj,predeclared_positive_P_source=conditional,
            satisfies_deficit_only=(du>0 and do<=0)if conditional else None,
            refutation_delta_U_nonpositive=(du<=0)if conditional else None,refutation_delta_O_positive=(do>0)if conditional else None))
    table('all_five_source_primary_UO_contrasts.csv',source_rows);table('all_twenty_source_corner_cold_UO_values.csv',source_values)
    percase_rows=[dict(case_id=case,track=k,alias=ALIASES[k],**v)for(case,k),v in percase.items()]
    table('all_forty_case_cold_UO_values.csv',percase_rows)
    for b in plan['quality'].values():
        if isinstance(b,dict)and'path'in b and'sha256'in b:
            raw=Path(b['path']).read_bytes();assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    primary=[x for x in source_rows if x['predeclared_positive_P_source']]
    fact=dict(status='COMPLETE_CURRENT_SIGNED_SUPPORT_INTERPRETATION_NOT_NEW_QUALITY_DECISION',H_P_DEFICIT_ONLY=all(x['satisfies_deficit_only']for x in primary),
        hypothesis_sources=4,refuting_sources=[x['source']for x in primary if not x['satisfies_deficit_only']],
        all_five_source_UO=source_rows,group_summaries=summaries,raw_rows=2240,new_physical_rows=1680,carried_rows=560,
        direct_new_group_controls=300,max_direct_pair_identity_residual=max(x['max_absolute_identity_residual']for x in direct),
        all_four_corner_GT_amplitudes_exactly_equal=True,original_absolute_errors_exactly_reproduced=True,
        full_original_quality='ALL6_REGRESSION_STOP_17340_COSTS30_CORES_PRESERVED',new_model_array_physical_or_Q_calls_in_analysis=0,
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',original_FM_main_cause='NOT_UNIQUELY_IDENTIFIED',
        analysis_wall_seconds=time.monotonic()-start)
    save('analysis_result.json',fact)
    files=[]
    for q in out.iterdir():
        raw=q.read_bytes();files.append(dict(path=str(q),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
    save('analysis_manifest.json',dict(files=files,new_measurements_in_analysis=False))
    print(json.dumps(dict(H_P_DEFICIT_ONLY=fact['H_P_DEFICIT_ONLY'],source_contrasts=source_rows,
        arm_summaries=[x for x in summaries if x['group']in('left_arm','right_arm')],analysis_seconds=fact['analysis_wall_seconds'],
        runtime={k:result[k]for k in ('identity','setup_seconds','physical_seconds','elapsed_seconds','IO_rejections','phase_rng_unchanged','grad_flag_unchanged','cuda_initialized','max_observed_rss_bytes')})))

if __name__=='__main__':main()
