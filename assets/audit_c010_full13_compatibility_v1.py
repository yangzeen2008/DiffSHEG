"""Independent integer25 products and exact two-dimensional Schur certificate."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import require,bounded_json,file_binding
OUT=ROOT/'logs/c010_full13_compatibility_CPU_20261026'
SOURCE=ROOT/'logs/c010_certificate_two_real_20261026T013055Z'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();result=read(OUT/'CPU_result_v1.json');plan=read(OUT/'frozen_plan_v1.json');geometry=read(OUT/'full13_exact_geometry_v1.json')
    for b in plan['inputs']+result['source_bindings']:require(file_binding(b['path'])==b,'Frozen actual old vectors and new result')
    spec=read(SOURCE/'disabled_next_full_coordinate_CPU_v1.json');inventory=read(spec['inventory_binding']['path']);old=read(spec['old11_registry_binding']['path'])
    vectors=[];cache={};checks=0
    def check(ok,message):
        nonlocal checks
        checks+=1;require(ok,message)
    for row in inventory['rows']:
        path=row['binding']['path']
        if path not in cache:
            with np.load(path,allow_pickle=False) as z:cache[path]={k:z[k].copy() for k in z.files}
        values=np.concatenate([cache[path][k].astype(np.float64).ravel() for k in row['keys']])
        ratios=[float(v).as_integer_ratio() for v in values];den=max(q for _,q in ratios)
        vectors.append(([n*(den//q) for n,q in ratios],den))
    integer_dot=lambda u,v:F(sum(a*b for a,b in zip(u[0],v[0])),u[1]*v[1])
    B=[[integer_dot(vectors[i],vectors[j]) for j in (11,12)] for i in range(11)]
    C=[[F(0)]*2 for _ in range(2)]
    for i in range(2):
        for j in range(i+1):C[i][j]=C[j][i]=integer_dot(vectors[11+i],vectors[11+j])
    for i in range(11):
        for j in range(2):check(B[i][j]==F(geometry['B_exact'][i][j]),'Independent integer new cross product')
    for i in range(2):
        for j in range(i+1):check(C[i][j]==F(geometry['C_exact'][i][j]),'Independent integer new squared or mutual product')
    A=[[F(x) for x in row] for row in old['Gram_exact']];full=[[F(x) for x in row] for row in geometry['full13_Gram_exact']]
    X=[[F(x) for x in col] for col in geometry['A_inverse_B_columns_exact']]
    for i in range(11):
        for j in range(11):check(full[i][j]==A[i][j],'Old121 elements reused exactly')
        for j in range(2):check(sum((q*x for q,x in zip(A[i],X[j])),F(0))==B[i][j],'Independent exact block solve residual')
    S=[[C[i][j]-sum((B[k][i]*X[j][k] for k in range(11)),F(0)) for j in range(2)] for i in range(2)]
    for i in range(2):
        for j in range(2):check(S[i][j]==F(geometry['Schur_exact'][i][j]),'Independent exact residual Gram')
    determinant=S[0][0]*S[1][1]-S[0][1]*S[1][0]
    check(S[0][1]==S[1][0] and str(determinant)==geometry['Schur_determinant_exact'],'Symmetry and determinant identity')
    pd=S[0][0]>0 and determinant>0
    check(pd==geometry['full13_positive_definite'] and old['saved_Gram_positive_definite'],'Correct positive-definite extension implication')
    check(result['new_direction_constructed'] is False and result['parameter_or_motion_candidate_created'] is False,'Existence proof only')
    require('torch' not in sys.modules and time.monotonic()-started<180,'CPU bounded without model/AD')
    audit=dict(status='INDEPENDENT_INTEGER25_PRODUCTS_AND_EXACT_SCHUR_FULL13_PASS',checks=checks,
        old_Gram_entries_reused=121,new_integer_products=25,full13_positive_definite=pd,
        common_strict_descent_exists_in_saved_gradient_model=pd,direction_constructed=False,
        full76_actual_quality='NOT_EVALUATED',CPU_seconds=time.monotonic()-started,
        new_model_calls=0,new_sampling=0,AD=0,updates=0,target_or_label_payload_reads=0,
        source_binding=file_binding(__file__),result_binding=file_binding(OUT/'CPU_result_v1.json'),queued_actions=[])
    bounded_json(OUT/'independent_readback_v1.json',audit);print(json.dumps(audit))


if __name__=='__main__':main()
