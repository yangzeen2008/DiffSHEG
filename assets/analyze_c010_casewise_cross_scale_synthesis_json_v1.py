"""One complete casewise synthesis of already measured scalar CSVs only."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'logs/c010_current_four_corner_signed_support_CPU_20261109_v2'
P=ROOT/'logs/c010_casewise_cross_scale_synthesis_JSON_20261109_v1'
ALIASES={'EE':'D00','AA':'D11','AE':'D10','EA':'D01'}
PAIRS=[('AE','EE'),('EA','EE'),('EA','AE'),('AA','AE'),('AA','EA'),('AA','EE')]
def mean(xs):
    xs=list(xs);assert xs;return math.fsum(xs)/len(xs)
def bind(p):
    raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
    start=time.monotonic();P.mkdir(exist_ok=False)
    def save(name,obj):
        with (P/name).open('x',encoding='utf-8')as f:json.dump(obj,f,indent=2,allow_nan=False)
    def table(name,rows):
        with (P/name).open('x',encoding='utf-8-sig',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Freeze the developmental descriptive test before reading per-case values.
    save('analysis_scope.json',dict(question='Does local cold excess coexist with full60 deficit within a single current case?',
        hypothesis='H_CASE_CONFLICT_D10_LEFT_ANY: at least one D10 left-arm case has mean signed first3-block amplitude error>0 and full60 signed amplitude error<0',
        threshold=0,missing_required_data='UNKNOWN',developmental_existing_panel_not_independent_confirmation=True,
        all40cases_8groups_6original_comparisons_retained=True,
        weaker_and_stronger_descriptions=['any cold block over plus full under','mean cold signed over plus full under','all3 cold blocks over plus full under'],
        geometry='For SO3 dF=dW/6+5dX/6; face uses dF=dW+dB. Contributions are geometric identities, not causal responsibility fractions.',
        new_arrays_GT_physical_models_Q_or_remote_actors=0,old_unused_budget_not_used=True))
    manifest=json.loads((SOURCE/'final_delivery_manifest.json').read_text('utf-8'));known={b['path']:b for b in manifest['files']}
    inputs=[SOURCE/'analysis/all_2240_current_signed_amplitudes.csv',SOURCE/'analysis/all_320_case_group_support_partitions.csv',
        SOURCE/'analysis/analysis_result.json',SOURCE/'final_state.json']
    for q in inputs:assert bind(q)==known[str(q)]
    with inputs[0].open(encoding='utf-8-sig',newline='')as f:raw=list(csv.DictReader(f))
    with inputs[1].open(encoding='utf-8-sig',newline='')as f:parts=list(csv.DictReader(f))
    assert len(raw)==2240 and len(parts)==320
    rows=[]
    for x in raw:
        y=dict(x)
        for k in ('prediction','target','signed_error','absolute_error','deficit','excess'):y[k]=float(y[k]);assert math.isfinite(y[k])
        for k in ('seed','start','stop'):y[k]=int(y[k])
        assert y['signed_error']==y['prediction']-y['target'] and y['absolute_error']==abs(y['signed_error'])
        rows.append(y)
    groups=sorted({(x['kind'],x['group'])for x in rows});cases=sorted({x['case_id']for x in rows})
    assert len(groups)==8 and len(cases)==10
    partitions={(x['case_id'],x['track'],x['kind'],x['group']):x for x in parts};assert len(partitions)==320
    joined=[];index={};max_residual=0
    for case in cases:
        for track,alias in ALIASES.items():
            for kind,group in groups:
                match=[x for x in rows if x['case_id']==case and x['track']==track and x['kind']==kind and x['group']==group]
                full=next(x for x in match if x['span']=='full');cold=sorted([x for x in match if x['span']=='block'and x['stop']<=30],key=lambda x:x['start'])
                assert len(match)==7 and len(cold)==3
                part=partitions[case,track,kind,group]
                dF=float(part['prediction_full_squared'])-float(part['target_full_squared'])
                dW=float(part['prediction_within_block_mean_squared'])-float(part['target_within_block_mean_squared'])
                dX=float(part['prediction_cross_or_between_squared'])-float(part['target_cross_or_between_squared'])
                gesture=kind=='gesture_pairwise_rms_radians';within=dW/6 if gesture else dW;cross=dX*5/6 if gesture else dX
                residual=within+cross-dF;assert math.isclose(dF,within+cross,rel_tol=1e-12,abs_tol=1e-12)
                max_residual=max(max_residual,abs(residual));cold_signed=mean(x['signed_error']for x in cold)
                under=full['signed_error']<0;any_over=any(x['signed_error']>0 for x in cold);all_over=all(x['signed_error']>0 for x in cold)
                j=dict(case_id=case,source=full['source'],seed=full['seed'],track=track,alias=alias,kind=kind,group=group,
                    units='radians'if gesture else'native_face_coefficient',cold_mean_signed_error=cold_signed,
                    cold_U=mean(x['deficit']for x in cold),cold_O=mean(x['excess']for x in cold),cold_J=mean(x['absolute_error']for x in cold),
                    cold_over_blocks=sum(x['signed_error']>0 for x in cold),cold_under_blocks=sum(x['signed_error']<0 for x in cold),
                    full_prediction=full['prediction'],full_target=full['target'],full_signed_error=full['signed_error'],full_absolute_error=full['absolute_error'],
                    full_under=under,any_cold_over_and_full_under=any_over and under,
                    mean_cold_over_and_full_under=cold_signed>0 and under,all3_cold_over_and_full_under=all_over and under,
                    full_signed_squared_energy=dF,within_signed_squared_energy=dW,cross_or_between_signed_squared_energy=dX,
                    within_full_energy_contribution=within,cross_or_between_full_energy_contribution=cross,
                    geometric_identity_residual=residual,full_energy_under_despite_within_energy_nonnegative=dF<0 and dW>=0,
                    direct_new_pair_control=part['direct_new_pair_control']=='True')
                joined.append(j);index[case,track,kind,group]=j
    assert len(joined)==320;table('all_320_casewise_cross_scale_rows.csv',joined)
    summary=[]
    for track,alias in ALIASES.items():
        for kind,group in groups:
            selected=[x for x in joined if x['track']==track and x['kind']==kind and x['group']==group]
            summary.append(dict(track=track,alias=alias,kind=kind,group=group,cases=10,
                full_under_cases=sum(x['full_under']for x in selected),
                any_cold_over_with_full_under=sum(x['any_cold_over_and_full_under']for x in selected),
                mean_cold_over_with_full_under=sum(x['mean_cold_over_and_full_under']for x in selected),
                all3_cold_over_with_full_under=sum(x['all3_cold_over_and_full_under']for x in selected),
                full_under_with_within_energy_nonnegative=sum(x['full_energy_under_despite_within_energy_nonnegative']for x in selected),
                mean_cold_signed_error=mean(x['cold_mean_signed_error']for x in selected),mean_full_signed_error=mean(x['full_signed_error']for x in selected),
                mean_full_signed_squared_energy=mean(x['full_signed_squared_energy']for x in selected),
                mean_within_full_contribution=mean(x['within_full_energy_contribution']for x in selected),
                mean_cross_full_contribution=mean(x['cross_or_between_full_energy_contribution']for x in selected)))
    table('all_32_track_group_coexistence_summaries.csv',summary)
    paired=[]
    for candidate,baseline in PAIRS:
        for case in cases:
            for kind,group in groups:
                c=index[case,candidate,kind,group];b=index[case,baseline,kind,group]
                cp=partitions[case,candidate,kind,group];bp=partitions[case,baseline,kind,group]
                dF=float(cp['prediction_full_squared'])-float(bp['prediction_full_squared'])
                dW=float(cp['prediction_within_block_mean_squared'])-float(bp['prediction_within_block_mean_squared'])
                dX=float(cp['prediction_cross_or_between_squared'])-float(bp['prediction_cross_or_between_squared'])
                gesture=kind=='gesture_pairwise_rms_radians';within=dW/6 if gesture else dW;cross=dX*5/6 if gesture else dX
                assert c['full_target']==b['full_target'] and math.isclose(dF,within+cross,rel_tol=1e-12,abs_tol=1e-12)
                paired.append(dict(comparison=ALIASES[candidate]+'_vs_'+ALIASES[baseline],case_id=case,source=c['source'],seed=c['seed'],kind=kind,group=group,
                    delta_prediction_full_squared=dF,delta_prediction_within_squared=dW,delta_prediction_cross_or_between_squared=dX,
                    delta_within_full_contribution=within,delta_cross_full_contribution=cross,identity_residual=within+cross-dF,
                    original_delta_full_absolute_error=c['full_absolute_error']-b['full_absolute_error'],
                    original_delta_cold_J=c['cold_J']-b['cold_J'],delta_cold_U=c['cold_U']-b['cold_U'],delta_cold_O=c['cold_O']-b['cold_O'],
                    full_prediction_energy_drop_with_within_not_drop=dF<0 and dW>=0))
    assert len(paired)==480;table('all_480_paired_case_geometry_changes.csv',paired)
    source_means=[];panel_means=[]
    fields=['delta_prediction_full_squared','delta_prediction_within_squared','delta_prediction_cross_or_between_squared',
        'delta_within_full_contribution','delta_cross_full_contribution','original_delta_full_absolute_error','original_delta_cold_J','delta_cold_U','delta_cold_O']
    comparisons=list(dict.fromkeys(x['comparison']for x in paired))
    for comparison in comparisons:
        for kind,group in groups:
            selected=[x for x in paired if x['comparison']==comparison and x['kind']==kind and x['group']==group]
            panel_means.append(dict(comparison=comparison,kind=kind,group=group,**{k:mean(x[k]for x in selected)for k in fields},
                full_energy_drop_within_not_drop_cases=sum(x['full_prediction_energy_drop_with_within_not_drop']for x in selected)))
            for source in sorted({x['source']for x in selected}):
                pair=[x for x in selected if x['source']==source];assert len(pair)==2
                source_means.append(dict(comparison=comparison,source=source,kind=kind,group=group,**{k:mean(x[k]for x in pair)for k in fields}))
    assert len(panel_means)==48 and len(source_means)==240
    table('all_48_paired_panel_geometry_changes.csv',panel_means);table('all_240_paired_source_geometry_changes.csv',source_means)
    chosen=[x for x in joined if x['track']=='AE'and x['group']=='left_arm']
    conflicts=[x for x in chosen if x['mean_cold_over_and_full_under']]
    quality=json.loads(inputs[3].read_text('utf-8'))['all_gains_regressions_equalities']
    fact=dict(status='COMPLETE_CASEWISE_COMPLETED_SCALAR_SYNTHESIS_NOT_NEW_PHYSICAL_OR_QUALITY_RESULT',
        H_CASE_CONFLICT_D10_LEFT_ANY=bool(conflicts),D10_left_strong_conflict_cases=len(conflicts),
        D10_left_strong_conflict_case_ids=[x['case_id']for x in conflicts],
        all32_group_summaries=summary,all48_panel_geometry_changes=panel_means,max_case_partition_identity_residual=max_residual,
        joined_case_group_rows=320,paired_case_rows=480,paired_source_rows=240,paired_panel_rows=48,
        original_H_P_DEFICIT_ONLY=False,original_quality='ALL6_REGRESSION_STOP_17340_COSTS30_CORES_PRESERVED',
        all_gains_regressions_equalities=quality,new_arrays_GT_physical_models_Q_or_actors=0,
        scope='Observed current outputs and exact geometric identities; no causal responsibility fraction, no population confirmation or new recipe',
        naturalness='NOT_MEASURED',coordination='NOT_ESTABLISHED',historical_unknowns_and_current_IO11_and_observer_PID_UNKNOWN='PRESERVED',
        analysis_seconds=time.monotonic()-start)
    save('result.json',fact);save('input_bindings.json',dict(inputs=[bind(q)for q in inputs],source=bind(Path(__file__)),new_remote_contacts=0))
    assert time.monotonic()-start<10
    save('output_manifest.json',dict(files=[bind(q)for q in P.iterdir()if q.is_file()],new_measurement=False))
    print(json.dumps(dict(H_CASE_CONFLICT_D10_LEFT_ANY=fact['H_CASE_CONFLICT_D10_LEFT_ANY'],D10_left_conflict_cases=conflicts,
        arm_summaries=[x for x in summary if x['group']in('left_arm','right_arm')],
        D10_R_geometry=[x for x in panel_means if x['comparison']=='D10_vs_D00'and x['group']in('left_arm','right_arm')],
        analysis_seconds=fact['analysis_seconds'])))
if __name__=='__main__':main()
