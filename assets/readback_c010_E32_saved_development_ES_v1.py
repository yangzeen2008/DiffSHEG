"""Framework-free readback of saved ES terms and same-clip comparisons."""
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import bounded_json,file_binding,require


def main():
    out=ROOT/'logs/c010_E32_saved_development_ES_CPU_20261026'
    read=lambda p:json.loads(Path(p).read_text('utf8'))
    p=read(out/'frozen_plan_v1.json');r=read(out/'result_v1.json');checks=0;largest=0.
    def equal(a,b,tol=1e-12):
        nonlocal checks,largest
        checks+=1;err=abs(a-b);largest=max(largest,err);require(err<=tol,'Independent term/aggregate arithmetic')
    require(len(r['rows'])==8 and r['parsed_label_reads']==8 and r['real_model_calls']==r['new_sampling']==r['AD']==r['updates']==0,'All eight original pairs only')
    for row in r['rows']:
        for name in p['variants']:
            for precision in ('FP64','FP32','SciPy_FP64'):
                v=row['values'][name][precision];d1,d2,d12=[v[k] for k in ('distance_x1_target','distance_x2_target','distance_x1_x2')]
                tol=p['geometry_FP32_atol'] if precision=='FP32' else 1e-12
                equal(math.fsum([d1,d2,-d12])/2,v['score'],tol);equal(math.fsum([d1,d2])/2,v['attraction'],tol);equal(d12/2,v['repulsion'],tol)
        for name in ('C32','E32'):
            core=row['old_quality'][name]['core']
            for item in core:require(item['passed']==(item['baseline']>0 and item['candidate']<=.95*item['baseline']),'Unchanged physical-quality five-percent rule')
            require(row['old_quality'][name]['all_five_pass']==all(x['passed'] for x in core),'No single-case quality-promotion substitution')
    for name in p['variants']:
        for k in ('score','attraction','repulsion'):equal(math.fsum(row['values'][name]['FP64'][k] for row in r['rows'])/8,r['mean_scores'][name][k])
    for key,c in r['comparisons'].items():
        name,base=key.split('_vs_');decreased=0;above_resolution=0;failed_quality=0
        for row,delta in zip(r['rows'],c['clips']):
            require(row['identity']['clip']==delta['clip'],'No clip reordering')
            for k in ('score','attraction','repulsion'):equal(math.fsum([row['values'][name]['FP64'][k],-row['values'][base]['FP64'][k]]),delta['delta'][k])
            equal(delta['delta']['attraction']-delta['delta']['repulsion'],delta['delta']['score'])
            decreased+=delta['delta']['score']<0;above_resolution+=delta['delta']['score']<-p['comparison_resolution']
            failed_quality+=delta['delta']['score']<0 and not row['old_quality'][name]['all_five_pass']
        for k in ('score','attraction','repulsion'):equal(math.fsum(x['delta'][k] for x in c['clips'])/8,c['mean_delta'][k])
        require(decreased==c['score_decreases'] and above_resolution==c['score_decreases_over_fixed_resolution'] and failed_quality==c['score_decrease_and_original_quality_fails'],'All directional/source counts')
        equal(c['mean_delta']['score']/r['mean_scores'][base]['score'],c['relative_mean_score_delta'])
    require('torch' not in sys.modules and not any(k.startswith(('models.','trainers.')) for k in sys.modules),'No model/framework in reader')
    for b in p['inputs']:require(file_binding(b['path'])=={k:b[k] for k in ('path','bytes','sha256')},'All original sources retained')
    bounded_json(out/'scalar_readback_v1.json',dict(status='SAVED_DEVELOPMENT_ES_SCALAR_READBACK_PASS',checks=checks,maximum_absolute_difference=largest,
        real_model_calls=0,new_sampling=0,AD=0,updates=0,label_payload_reads=0,source_bindings=[file_binding(Path(__file__)),file_binding(out/'result_v1.json'),file_binding(out/'frozen_plan_v1.json')]))
    print(json.dumps(dict(status='SAVED_DEVELOPMENT_ES_SCALAR_READBACK_PASS',checks=checks,maximum_absolute_difference=largest)))


if __name__=='__main__':main()
