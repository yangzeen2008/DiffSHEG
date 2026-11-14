"""Independent formula/FP32 bytes and exact13 rounded-step projections."""
from fractions import Fraction as F
from pathlib import Path
import json
import math
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import bounded_json,file_binding,require
from utils.c010_range_finite_readback_v1 import point_hash
OUT=ROOT/'logs/c010_fixed13_direction_CPU_20261026'
PARENT=ROOT/'logs/c010_full13_compatibility_CPU_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();p=read(OUT/'CPU_preparation_v1.json');direction_report=read(OUT/'direction_CPU_v1.json');rule=read(OUT/'frozen_construction_rule_v1.json')
    for b in p['source_bindings']+[p['direction_binding'],p['direction_CPU_binding'],p['point_package_binding']]:require(file_binding(b['path'])==b,'Immutable construction sources and packet')
    plan=read(PARENT/'disabled_next13_direction_design_v1.json');geometry=read(plan['exact13_geometry_binding']['path']);registry=read(plan['inventory_binding']['path'])
    with np.load(p['direction_binding']['path'],allow_pickle=False) as z:d=np.concatenate([z[k].ravel() for k in ('DC','AC')])
    with np.load(p['point_package_binding']['path'],allow_pickle=False) as z:packet={k:z[k].copy() for k in z.files}
    with np.load(plan['frozen_original_baseline_parameter_bytes_binding']['path'],allow_pickle=False) as z:original=[z['baseline_'+k].copy() for k in ('DC','AC')]
    checks=0;maxerror=0.
    def check(ok,message):
        nonlocal checks
        checks+=1;require(ok,message)
    def near(a,b):
        nonlocal maxerror
        error=abs(a-b)/max(1.,abs(b));maxerror=max(maxerror,error);check(error<1e-11,'Independent scalar construction readback')
    check(d.shape==(3096,) and d.dtype==np.float64 and np.isfinite(d).all(),'One saved finite full direction')
    near(math.fsum(float(v)**2 for v in d),1.)
    normals=[];cache={};norms=[]
    for row in registry['rows']:
        b=row['binding'];check(file_binding(b['path'])==b,'Fixed existing complete normal binding')
        if b['path'] not in cache:
            with np.load(b['path'],allow_pickle=False) as z:cache[b['path']]={k:z[k].copy() for k in z.files}
        values=np.concatenate([cache[b['path']][k].astype(np.float64).ravel() for k in row['keys']]);normals.append(values)
        norms.append(math.sqrt(math.fsum(float(v)**2 for v in values)))
    lam=direction_report['right_inverse_multipliers']
    for i in range(13):
        residual=math.fsum(float(F(geometry['full13_Gram_exact'][i][j]))/(norms[i]*norms[j])*lam[j] for j in range(13))-1
        near(residual,0.)
    # Verify the chosen formula by scalar sums, without repeating the solve.
    raw=[-math.fsum(float(g[k])/norm*weight for g,norm,weight in zip(normals,norms,lam)) for k in range(3096)]
    length=math.sqrt(math.fsum(v*v for v in raw));near(length,direction_report['raw_norm'])
    for actual,expected in zip(d,raw):near(float(actual),expected/length)
    for i,g in enumerate(normals):
        slope=math.fsum(float(v)*float(q) for v,q in zip(g,d));check(slope<0,'All13 unit-direction signs')
        near(slope,direction_report['physical_unit_slopes'][i])
    for k,source in zip(('DC','AC'),original):
        check(np.array_equal(source,packet['baseline_'+k]),'Original baseline bytes exact')
        expected=(source.astype(np.float64)+(1/1024)*packet['direction_'+k]).astype(np.float32)
        check(np.array_equal(expected,packet['plus_'+k]),'Exact prescribed FP32 point formula')
    check(point_hash(original)==p['expected_original_parameter_hash'],'Original W544 hash')
    check(point_hash([packet['plus_'+k] for k in ('DC','AC')])==p['candidate_parameter_hash'],'Candidate byte hash')
    check(np.array_equal(d,np.concatenate([packet['direction_'+k].ravel() for k in ('DC','AC')])),'Packet uses the one certified direction')
    delta=np.concatenate([(packet['plus_'+k].astype(np.float64)-packet['baseline_'+k].astype(np.float64)).ravel() for k in ('DC','AC')])
    ratios=[float(v).as_integer_ratio() for v in delta];dd=max(q for _,q in ratios);dn=[n*(dd//q) for n,q in ratios]
    exact=[]
    for row,g,prediction in zip(registry['rows'],normals,p['predicted_plus_changes']):
        ratios=[float(v).as_integer_ratio() for v in g];gd=max(q for _,q in ratios);gn=[n*(gd//q) for n,q in ratios]
        value=F(sum(a*b for a,b in zip(gn,dn)),gd*dd)
        check(value<0 and prediction['name']==row['name'] and prediction['identity']==row['source_identity'],'Exact integer13 FP32 prediction signs and identities')
        near(float(value),prediction['predicted_plus_change']);exact.append(dict(name=row['name'],value=str(value)))
    error=math.sqrt(math.fsum((float(a)-float(b)/1024)**2 for a,b in zip(delta,d)))/(1/1024)
    near(error,p['relative_FP32_rounding_error_L2']);check(error<math.sqrt(np.finfo(np.float32).eps),'Original rounding cap')
    check('torch' not in sys.modules and time.monotonic()-started<180,'CPU only, no model/AD')
    result=dict(status='FIXED13_DIRECTION_FORMULA_BYTES_AND_INTEGER13_PREDICTIONS_PASS',checks=checks,max_relative_or_unit_absolute_error=maxerror,
        exact_rounded_step_predictions=exact,right_inverse_solve_repeated=False,CPU_seconds=time.monotonic()-started,
        new_model_calls=0,new_sampling=0,AD=0,updates=0,target_or_label_payload_reads=0,new_parameter_points_created_in_audit=0,
        actual_finite_quality='NOT_EVALUATED',source_binding=file_binding(__file__),preparation_binding=file_binding(OUT/'CPU_preparation_v1.json'),queued_actions=[])
    bounded_json(OUT/'independent_readback_v1.json',result)
    print(json.dumps({k:result[k] for k in ('status','checks','max_relative_or_unit_absolute_error','CPU_seconds')}))


if __name__=='__main__':main()
