"""Interpret stored C7 fixed risks beside existing A/B risks and quality.

Standard-library scalar JSON only; no risk evaluation or model calls.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'logs/c010_saved_endpoint_evaluation_real_20261106_eval_v2'
NEW=ROOT/'logs/c010_C7_real_20261107_single_v1'
OUT=ROOT/'logs/c010_C7_matched_risk_transfer_CPU_20261107_v1'
INPUTS={}


def bind(p):
    p=Path(p).resolve();b=p.read_bytes()
    return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())


def read(p,expected=None):
    p=Path(p).resolve();b=bind(p);assert b['bytes']<=4*1024*1024
    if expected is not None:assert b==expected
    INPUTS[str(p)]=b
    return json.loads(p.read_text(encoding='utf-8'))


def save(name,obj):
    with (OUT/name).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def main():
    assert not OUT.exists(),'Preserve prior publications'
    old_panel=read(ROOT/'logs/c010_saved_endpoint_evaluation_launch_20261106_eval_v2/panel_summary_v1.json')
    new_panel=read(ROOT/'logs/c010_C7_single_attempt_summary_CPU_20261107_v1/summary_v1.json')
    def checked_panel_input(panel,path):
        b=next(b for b in panel['input_bindings'] if Path(b['path']).resolve()==path.resolve())
        return read(path,b)
    old=checked_panel_input(old_panel,OLD/'fixed_risk/summary.json')
    new=checked_panel_input(new_panel,NEW/'fixed_risk/summary.json')
    oc=read(OLD/'fixed_risk/completion.json');nc=checked_panel_input(new_panel,NEW/'fixed_risk/completion.json')
    assert oc['definition_binding']==nc['definition_binding']
    definition=read(nc['definition_binding']['path'],nc['definition_binding'])
    assert oc['rows']==11136 and nc['rows']==3712
    assert oc['optimizer_updates']==nc['optimizer_updates']==0
    assert old['aggregation']==new['aggregation']
    for summary in (old,new):
        assert not summary['population_risk_measured'] and not summary['sufficient_training_proven']
    metrics=definition['original_FP32_sum_order']+['original_nine_total']
    assert len(metrics)==10
    risks={'E9':old['risk']['E9'],'A':old['risk']['A_nine'],
           'C7':new['risk']['C7_group'],'B':old['risk']['B_four']}
    relative=definition['grid']['risk_direction_relative_resolution']
    absolute=definition['grid']['risk_direction_absolute_resolution']
    def pair(a,b):
        margin=absolute+relative*max(abs(a),abs(b))
        return dict(delta=b-a,change_percent=100*(b/a-1),resolution_margin=margin,
            direction='lower' if b<a-margin else 'higher' if b>a+margin else 'within_original_numeric_resolution')
    rows=[]
    def append(support,scope,axis,stratum,values):
        for metric in metrics:
            v={t:values[t][metric] for t in risks}
            assert all(math.isfinite(x) and x>0 for x in v.values())
            rows.append(dict(support=support,scope=scope,source_axis=axis,stratum=stratum,metric=metric,
                values=v,change_from_E9={t:pair(v['E9'],v[t]) for t in ('A','C7','B')},
                C7_vs_A=pair(v['A'],v['C7']),C7_vs_B=pair(v['B'],v['C7']),
                stored_ascending_order=sorted(v,key=v.get)))
    for support,count in [('train',4),('development',5)]:
        rr={t:r[support] for t,r in risks.items()}
        assert all(len(v['sources'])==count for v in rr.values())
        append(support,'aggregate',None,'weighted',{t:v['mean_weighted_risk'] for t,v in rr.items()})
        for stratum in definition['grid']['prefix_strata']:
            append(support,'aggregate',None,stratum,{t:v['mean_by_stratum'][stratum] for t,v in rr.items()})
        for axis in range(count):
            ss={t:v['sources'][axis] for t,v in rr.items()}
            assert all(v['source_axis']==axis for v in ss.values())
            append(support,'source',axis,'weighted',{t:v['weighted_risk'] for t,v in ss.items()})
            for stratum in definition['grid']['prefix_strata']:
                append(support,'source',axis,stratum,{t:v['strata'][stratum] for t,v in ss.items()})
    assert len(rows)==330
    persistence=read(ROOT/'logs/c010_C7_fixed_residual_persistence_CPU_20261107_v1/result_v1.json')
    def select(support,scope,axis,stratum,metric):
        return next(r for r in rows if (r['support'],r['scope'],r['source_axis'],r['stratum'],r['metric'])
                    ==(support,scope,axis,stratum,metric))
    aggregate=[select(s,'aggregate',None,'weighted',m) for s in ('train','development')
               for m in ('loss_model_pred','original_nine_total')]
    lawrence=[select('development','source',4,'weighted',m) for m in metrics]
    assert all(r['C7_vs_A']['direction']=='higher' and r['C7_vs_B']['direction']=='lower' for r in aggregate)
    assert all(r['change_from_E9'][t]['direction']=='lower' for r in lawrence for t in ('A','C7','B'))
    quality=dict(C7_aggregate_cores=new_panel['comparisons']['C7_vs_E9']['benefit_checks'],
        Lawrence_costs=persistence['by_source']['val_chain_04000'],
        Lawrence_jerk=[r for r in persistence['source_arm_jerk_display'] if r['clip']=='val_chain_04000'])
    mixed=[r for r in rows if r['scope']=='aggregate' and r['stratum']=='weighted' and
           (r['C7_vs_A']['direction']!='higher' or r['C7_vs_B']['direction']!='lower')]
    result=dict(schema='c010_C7_matched_risk_transfer_v1',status='COMPLETE_SAVED_RISK_INTERPRETATION_NO_NEW_MEASUREMENTS',
        definition_binding=nc['definition_binding'],aggregation=new['aggregation'],
        common_metrics=metrics,rows=rows,aggregate_CFM_and_nine=aggregate,Lawrence_all_ten=lawrence,
        aggregate_weighted_exceptions_to_A_C7_B_order=mixed,existing_quality=quality,
        inference=dict(C7_risk_reduction_observed=True,
            aggregate_CFM_and_nine_order='A lower than C7 lower than B on both supports beyond original numeric resolution',
            all_nine_components_plus_total_Lawrence_lower_than_E9_in_each_recipe=True,
            original_numeric_resolution_is_not_statistical_confidence=True,
            no_proof_of_common_cause=True,training_sufficiency_identified=False,
            population_target_bias_identified=False,new_repair_direction_identified=False,
            no_current_network_gradient_or_noise_resampling_needed_to_repeat_this_question=True),
        scope_limits=['Risk uses fixed train16/development100 34-frame windows, two prefix strata and fixed tau/noise grid.',
            'Generated quality uses four-window60-frame self-history outputs and different inference seeds.',
            'Same recording identity does not make risk and quality the same random variable or causal pairing.',
            'Objective totals with different definitions are never compared.',
            'Historical missing-field byte identity remains uncertified; no population risk or independence claimed.',
            'Original runtime metadata STOP retained; no execution resumed.'],
        default_promotion=False,queue=[])
    for name in ('2026-11-02-c010-original-target-identification-feasibility.md',
        '2026-11-02-c010-finite-risk-target-identifiability.md',
        '2026-11-07-c010-c7-fixed-residual-persistence.md'):
        p=ROOT/'paper-workbench/records'/name;b=bind(p);INPUTS[b['path']]=b
    assert not any(n.split('.')[0] in ('torch','numpy','models','trainers','datasets') for n in sys.modules)
    assert all(bind(b['path'])==b for b in INPUTS.values())
    OUT.mkdir()
    save('result_v1.json',result)
    flat=[dict(support=r['support'],scope=r['scope'],source_axis=r['source_axis'],stratum=r['stratum'],
        metric=r['metric'],**r['values'],C7_E9_change_percent=r['change_from_E9']['C7']['change_percent'],
        C7_A_direction=r['C7_vs_A']['direction'],C7_B_direction=r['C7_vs_B']['direction']) for r in rows]
    with (OUT/'all330_common_definition_risks_v1.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    save('completion_v1.json',dict(status=result['status'],input_bindings=list(INPUTS.values()),inputs_unchanged=True,
        source_binding=bind(Path(__file__)),common_summary_coordinates=330,raw_risk_rows_recomputed=0,
        model_calls=0,VJPs=0,optimizer_updates=0,new_generation=0,new_motion_measurements=0,
        risk_evaluator_calls=0,quality_evaluator_calls=0,array_or_weight_loads=0,queue=[],
        output_bindings=[bind(OUT/n) for n in ('result_v1.json','all330_common_definition_risks_v1.csv')]))
    print(json.dumps(dict(aggregate=aggregate,Lawrence=lawrence,
        aggregate_exceptions=[dict(support=r['support'],metric=r['metric'],A=r['values']['A'],C7=r['values']['C7'],
            B=r['values']['B'],C7_vs_A=r['C7_vs_A']['direction'],C7_vs_B=r['C7_vs_B']['direction']) for r in mixed]),
        ensure_ascii=False,indent=2))


if __name__=='__main__':main()
