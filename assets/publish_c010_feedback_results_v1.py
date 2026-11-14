"""Present immutable existing results as tables and an exportable figure.

No model, motion, label, FK, loss or quality producer is loaded.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'logs/c010_feedback_results_draft_CPU_20261102'
ROUTE=ROOT/'logs/c010_e095_output_paths_CPU_20261102'
RISK=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4/fixed_risk_and_archived_quality_summary_v1.json'
MODELS=('control','low_lr');TERMS=('arm','shared','interaction','total')
FIELDS=('amplitude_absolute_GT_error_cm','position_MSE_cm2','local_arm_jerk_energy_rad2_per_frame6')
BINS=('steps_1_10','steps_11_20','steps_21_30','steps_31_40','steps_41_50')


def read(p):return json.loads(Path(p).read_text('utf8'))


def bind(p):
    p=Path(p);h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return dict(path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest())


def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)


def main():
    assert not OUT.exists(),'Exclusive publication export of saved results'
    OUT.mkdir();started=time.monotonic()
    inputs=[Path(__file__),RISK,ROUTE/'all960_output_route_summaries_v1.json',ROUTE/'final_handoff_v1.json',
        ROUTE/'independent_readback_v1.json',ROOT/'logs/c010_feedback_correction_review_CPU_20261102/final_handoff_v1.json']
    bindings=[bind(p) for p in inputs]
    save('presentation_plan_v1.json',dict(status='FROZEN_BEFORE_EXISTING_RESULT_PRESENTATION',inputs=bindings,
        role='Paper-workbench draft assets, not a new scientific experiment or final-test result',
        table='Extract saved original fixed risk and saved output-route contrasts; no metric recomputation',
        figure='Both E14s, right hand40:50, all five original step bins, all four G/E contexts; display arithmetic mean with finite min-max context bands, never confidence intervals',
        limits=['One repeatedly exposed TRAIN source/seed for the route figure',
            'Different model own-state supports; no pure parameter-effect subtraction',
            'Fixed-own-carry algebraic diagnostics, not candidate trajectories',
            'Local jerk output-route dependence is a metric identity, not new neural attribution'],
        bounds=dict(CPU_seconds=120,output_bytes=16<<20),
        new_model_calls=0,new_physical_scores=0,new_quality_scores=0,label_payload_reads=0,parameter_updates=0))
    risk=read(RISK);route=read(ROUTE/'all960_output_route_summaries_v1.json')['records']
    assert read(ROUTE/'independent_readback_v1.json')['status']=='PASS_INDEPENDENT_OUTPUT_ROUTE_READBACK'
    assert risk['input_historical_missing_fields_exactness'] is False and risk['training_expectation_or_convergence_proven'] is False
    riskrows=[]
    for model in ('e9','control','low_lr'):
        values={s:risk['risk'][model][s]['mean_weighted_original_risk']['final_loss'] for s in ('train','development')}
        changes={s:(None if model=='e9' else next(c for c in risk['comparisons'] if c['baseline']=='e9' and c['candidate']==model)['splits'][s]['terms']['final_loss']['relative_change_percent']) for s in values}
        riskrows.append(dict(model=model,train=values['train'],development=values['development'],
            train_change_percent=changes['train'],development_change_percent=changes['development']))
    with (OUT/'risk_table_v1.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(riskrows[0]));writer.writeheader();writer.writerows(riskrows)
    rows=[]
    for model in MODELS:
        for stepbin in BINS:
            cells=sorted((r for r in route if r['model']==model and r['hand']=='RightHand' and r['global_start']==40 and r['bin']==stepbin),key=lambda x:x['context'])
            assert [r['context'] for r in cells]==[0,2,4,6]
            for field in FIELDS:
                for term in TERMS:
                    vv=[r['contrasts'][term][field] for r in cells]
                    rows.append(dict(model=model,step_bin=stepbin,field=field,term=term,
                        mean=math.fsum(vv)/4,minimum=min(vv),maximum=max(vv),
                        context_0=vv[0],context_2=vv[1],context_4=vv[2],context_6=vv[3]))
    assert len(rows)==120
    with (OUT/'route_ranges_v1.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save('figure_data_v1.json',dict(primary=dict(clip='1_wayne_0_111_111',seed=1234,hand='RightHand',global_span='40:50'),
        interval_semantics='Observed min-max across four fixed G/E contexts; not CI, SEM or independent repetitions',
        rows=rows,source_scalar_values=480))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                         'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(3,2,figsize=(11.8,8.4),sharex=True)
    colors=dict(arm='#0072B2',shared='#D55E00',interaction='#009E73',total='#333333')
    labels=dict(arm='Arm output U',shared='Shared Spine P',interaction='U-P interaction',total='Full arm-input effect')
    ylabels=('Amplitude error change (cm)','Position MSE change (cm$^2$)',r'Local jerk energy change ($10^{-3}$ rad$^2$/frame$^6$)')
    positions=np.arange(5)
    for col,model in enumerate(MODELS):
        axes[0,col].set_title('Original-LR E14' if model=='control' else 'Low-LR E14')
        for ri,field in enumerate(FIELDS):
            ax=axes[ri,col];scale=1000 if ri==2 else 1
            for term in TERMS:
                if ri==2 and term in ('shared','interaction'):continue
                dd=[next(r for r in rows if r['model']==model and r['field']==field and r['term']==term and r['step_bin']==b) for b in BINS]
                center=[r['mean']*scale for r in dd];lower=[r['minimum']*scale for r in dd];upper=[r['maximum']*scale for r in dd]
                ax.fill_between(positions,lower,upper,color=colors[term],alpha=.10,linewidth=0)
                ax.plot(positions,center,color=colors[term],label=labels[term],linewidth=1.8,
                    linestyle='--' if term=='total' else '-',marker='o' if term=='arm' else None,markersize=3)
            ax.axhline(0,color='#777777',linewidth=.8);ax.grid(axis='y',alpha=.18)
            ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
            ax.set_xticks(positions);ax.set_xticklabels(('1-10','11-20','21-30','31-40','41-50'))
            if col==0:ax.set_ylabel(ylabels[ri])
            if ri==2:ax.set_xlabel('Original RK4 step bin')
    handles,legendlabels=axes[0,0].get_legend_handles_labels()
    fig.suptitle('Arm-input feedback: output routes and quality tradeoffs',y=.985,fontsize=14)
    fig.legend(handles,legendlabels,loc='upper center',bbox_to_anchor=(.5,.956),ncol=4,frameon=False,fontsize=10)
    fig.text(.5,.025,'Wayne111 / seed1234 / right hand 40:50 / fixed own carry. Lines: context mean; bands: observed min-max, not confidence intervals.',ha='center',fontsize=8.2)
    fig.text(.5,.008,'Saved algebraic diagnostics only. Shared Spine and interaction are exactly zero for the local-arm metric by definition.',ha='center',fontsize=8.2)
    fig.subplots_adjust(left=.10,right=.98,bottom=.105,top=.88,hspace=.28,wspace=.23)
    for suffix in ('png','pdf','svg'):fig.savefig(OUT/('arm_output_routes_v1.'+suffix),dpi=180,facecolor='white')
    plt.close(fig)
    # Round-trip exports; this is presentation QA, not a new quality test.
    with (OUT/'route_ranges_v1.csv').open(encoding='utf8',newline='') as f:decoded=list(csv.DictReader(f))
    assert len(decoded)==120
    for actual,expected in zip(decoded,rows):
        for key in ('mean','minimum','maximum','context_0','context_2','context_4','context_6'):assert float(actual[key])==expected[key]
    for b in bindings:assert bind(b['path'])==b
    result=dict(status='COMPLETE_EXISTING_RESULTS_TABLE_AND_FIGURE_EXPORT',seconds=time.monotonic()-started,
        risk_table=riskrows,figure_rows=120,source_context_scalar_values=480,CSV_numeric_roundtrip_checks=840,
        interval_semantics='finite observed context ranges, no statistical uncertainty claim',
        artifacts=[bind(p) for p in sorted(OUT.iterdir()) if p.is_file()],inputs_unchanged=True,
        new_model_calls=0,new_physical_scores=0,new_quality_scores=0,label_payload_reads=0,parameter_updates=0,
        default_changed=False,old_quality_STOP=True,queued_actions=[])
    assert time.monotonic()-started<120 and sum(p.stat().st_size for p in OUT.iterdir())<16<<20
    save('presentation_result_v1.json',result)
    print(json.dumps(dict(status=result['status'],seconds=result['seconds'],risk_table=riskrows,rows=120),ensure_ascii=False))


if __name__=='__main__':main()
