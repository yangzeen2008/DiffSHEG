"""Decimal readback from original scalar records; no neural or loss calls."""
import hashlib
import json
from collections import defaultdict
from decimal import Decimal, localcontext
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'logs/c010_e095_fixed_risk_20261025/attempt4'
OUT=ROOT/'logs/c010_e095_time_prefix_risk_CPU_20261102_v2'


def read(p):return json.loads(p.read_text(encoding='utf8'))


def main():
    plan=read(OUT/'plan_v1.json');result=read(OUT/'result_v1.json')
    for b in plan['inputs']:
        raw=Path(b['path']).read_bytes()
        assert len(raw)==b['bytes'] and hashlib.sha256(raw).hexdigest()==b['sha256']
    assert sum(b['bytes'] for b in plan['inputs'])<=plan['maximum_input_bytes']
    p=read(BASE/'protocol_v1.json');raw=read(BASE/'fixed_risk_rows_v1.json')['records']
    D=lambda v:Decimal(str(v))
    by=defaultdict(list)
    for r in raw:
        for f,v in r['losses'].items():by[r['model'],r['split'],r['source_axis'],r['stratum'],r['flow_time'],f].append(D(v))
    checked_source=checked_pooled=0
    with localcontext() as context:
        context.prec=50
        average=lambda values:sum(values)/len(values)
        means={k:average(v) for k,v in by.items()}
        abs_eps=D(p['risk_direction_absolute_resolution']);rel_eps=D(p['risk_direction_relative_resolution'])
        def check(row,a,b):
            nonlocal checked_source
            assert abs(float(a)-row['baseline'])<=1e-12*max(1.,abs(float(a)))
            assert abs(float(b)-row['candidate_value'])<=1e-12*max(1.,abs(float(b)))
            assert abs(float(b-a)-row['delta'])<=1e-12*max(1.,abs(float(a)),abs(float(b)))
            eps=abs_eps+rel_eps*abs(a)
            direction='DOWN' if b-a < -eps else 'UP' if b-a > eps else 'WITHIN_NUMERICAL_RESOLUTION'
            assert row['direction']==direction
        for row in result['source_cells']:
            key=(row['split'],row['source_axis'],row['stratum'],row['flow_time'],row['field'])
            check(row,means[('e9',)+key],means[(row['candidate'],)+key]);checked_source+=1
        for row in result['pooled_cells']:
            ns=4 if row['split']=='train' else 5
            values=lambda model:[means[model,row['split'],s,row['stratum'],row['flow_time'],row['field']] for s in range(ns)]
            check(row,average(values('e9')),average(values(row['candidate'])));checked_pooled+=1
        for summary in result['summary']:
            selected=[r for r in result['pooled_cells'] if all(r[k]==summary[k] for k in ('split','candidate','field'))]
            assert len(selected)==16
            assert summary['pooled_time_prefix_directions']=={d:sum(r['direction']==d for r in selected) for d in ('DOWN','UP','WITHIN_NUMERICAL_RESOLUTION')}
    jerk=[r for r in result['source_cells'] if r['field']=='loss_jerk_rec']
    total=[r for r in result['source_cells'] if r['field']=='final_loss']
    total_up=[r for r in total if r['direction']=='UP']
    assert len(jerk)==288 and all(r['direction']=='DOWN' for r in jerk)
    assert len(total)==288 and len(total_up)==5 and all(r['flow_time']==.9375 for r in total_up)
    assert checked_source==2880 and checked_pooled==640
    output=dict(status='DECIMAL_TIME_PREFIX_RISK_READBACK_PASS',source_comparisons=checked_source,
        pooled_comparisons=checked_pooled,summary_groups=40,gesture_jerk_source_cells=288,
        gesture_jerk_source_down=288,total_risk_source_up=5,total_risk_up_times=[.9375],
        original_summary_reconstruction_checks=result['original_summary_reconstruction_checks'],
        model_calls=0,new_labels=0,parameter_updates=0,queued_actions=[])
    with (OUT/'independent_readback_v1.json').open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
    print(json.dumps(output,ensure_ascii=False))


if __name__=='__main__':main()
