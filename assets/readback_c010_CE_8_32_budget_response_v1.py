"""Alternative original _core aggregation and independent cost transitions."""
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    from assets.analyze_c010_CE_8_32_budget_response_v1 import OUT,banks,DOMAINS
    from utils.c010_es_control_evaluation import _core
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(OUT/'frozen_plan_v1.json');r=read(OUT/'result_v1.json');data=banks();keys=sorted(data['C8']);clips=sorted({x[0] for x in keys})
    seeds={c:sorted(k[1] for k in keys if k[0]==c) for c in clips};checks=0;largest=0.
    def equal(a,b):
        nonlocal checks,largest
        checks+=1;err=abs(a-b);largest=max(largest,err);require(err<1e-10,'Independent budget-response scalar readback')
    for name,bank in data.items():
        original=_core(bank,clips,seeds)
        for row in original:
            k=row['metric'];equal(row['baseline'],r['baseline_E9'][k]);equal(row['candidate'],r['endpoints'][name][k])
            equal((row['candidate']/row['baseline']-1)*100,r['endpoints_change_percent_vs_E9'][name][k])
    for family in ('C','E'):
        before,after=data[family+'8'],data[family+'32'];response=r['budget_responses'][family]
        changes=[];resolved=persistent=new=fail8=fail32=0
        for key in keys:
            for domain in DOMAINS:
                for metric,a in before[key]['candidate'][domain].items():
                    b=after[key]['candidate'][domain][metric];baseline=before[key]['baseline'][domain][metric]
                    f8,f32=a>baseline,b>baseline;fail8+=f8;fail32+=f32;resolved+=f8 and not f32;persistent+=f8 and f32;new+=f32 and not f8
                    changes.append(b-a)
        require(response['local_cost_changes']==dict(increase=sum(x>0 for x in changes),decrease=sum(x<0 for x in changes),equal=sum(x==0 for x in changes)),'All4624 within-family coordinate changes')
        require(response['relative_E9_cost_failures']==dict(at8=fail8,at32=fail32,persistent=persistent,resolved=resolved,new=new),'Exact failure transitions')
        for k,row in response['core_8_to_32'].items():
            a,b=r['endpoints'][family+'8'][k],r['endpoints'][family+'32'][k]
            equal(math.fsum([b,-a]),row['delta']);equal((b/a-1)*100,row['relative_change_percent'])
        for source in response['per_source']:
            clip=source['clip'];u={x['metric']:x['candidate'] for x in _core(before,[clip],{clip:seeds[clip]})}
            v={x['metric']:x['candidate'] for x in _core(after,[clip],{clip:seeds[clip]})}
            for k in u:equal(math.fsum([v[k],-u[k]]),source['core_deltas'][k])
            require(source['all_five_strictly_improve']==all(v[k]<u[k] for k in u),'Source joint direction')
    for k,item in r['supervision_budget_interaction'].items():
        absolute=math.fsum([r['endpoints']['E32'][k],-r['endpoints']['E8'][k],-r['endpoints']['C32'][k],r['endpoints']['C8'][k]])
        equal(absolute,item['absolute_difference_of_changes']);equal(absolute/r['baseline_E9'][k]*100,item['percentage_points_of_E9'])
    for b in p['inputs']:require(file_binding(b['path'])==b,'Original scalar files unchanged')
    require('torch' not in sys.modules and 'numpy' not in sys.modules,'No tensors, framework, labels or models')
    bounded_json(OUT/'scalar_readback_v1.json',dict(status='SAVED_CE_BUDGET_RESPONSE_INDEPENDENT_READBACK_PASS',checks=checks,
        maximum_absolute_difference=largest,original_quality_core_function_reused_for_alternative_grouping=True,
        real_model_calls=0,new_sampling=0,AD=0,updates=0,label_reads=0,source_bindings=[file_binding(Path(__file__)),file_binding(OUT/'result_v1.json')]))
    print(json.dumps(dict(status='SAVED_CE_BUDGET_RESPONSE_READBACK_PASS',checks=checks,maximum_absolute_difference=largest)))


if __name__=='__main__':main()
