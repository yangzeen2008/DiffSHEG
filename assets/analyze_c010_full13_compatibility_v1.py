"""Full-coordinate13-normal existence proof; no direction or parameter point."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from utils.c010_es_owned_process import require,file_binding,bounded_json
from utils.c010_solomon_block_readback_v1 import solve_exact
SOURCE=ROOT/'logs/c010_certificate_two_real_20261026T013055Z'
OUT=ROOT/'logs/c010_full13_compatibility_CPU_20261026'
read=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    started=time.monotonic();spec=read(SOURCE/'disabled_next_full_coordinate_CPU_v1.json');h=read(SOURCE/'final_handoff_v1.json')
    require(h['resources_closed'] and h['three_measured_rows_plane_linear_feasible'] is False and h['committed_updates']==0,'Real old-plane conflict and closed original measurement')
    bindings=[file_binding(__file__),file_binding(SOURCE/'disabled_next_full_coordinate_CPU_v1.json'),file_binding(SOURCE/'final_handoff_v1.json'),
        file_binding(ROOT/'utils/c010_solomon_block_readback_v1.py'),file_binding(ROOT/'utils/c010_es_owned_process.py')]
    for key in ('inventory_binding','old11_registry_binding'):
        b=spec[key];require(file_binding(b['path'])==b,'Frozen same-point inventory');bindings.append(b)
    inventory=read(spec['inventory_binding']['path']);old=read(spec['old11_registry_binding']['path'])
    rows=inventory['rows'];require(len(rows)==13 and rows[:11]==old['rows'] and old['saved_Gram_positive_definite'],'Reuse exact old11 positive-definite block and original13 order')
    for row in rows:
        require(row['coordinates']==3096 and row['parameter_point']==spec['expected_parameter_hash'],'Same named parameter point and3096 coordinates')
        require(file_binding(row['binding']['path'])==row['binding'],'Complete old gradient unchanged');bindings.append(row['binding'])
    bindings=list({b['path']:b for b in bindings}.values());OUT.mkdir(exist_ok=False)
    bounded_json(OUT/'frozen_plan_v1.json',dict(inputs=bindings,row_order=[r['name'] for r in rows],
        old_Gram_entries_reused=121,new_unique_exact_products=25,criterion='Old11 block PD plus exact2x2 Schur positive diagonal and determinant => full13 PD => common strict descent exists.',
        unknown_policy='Failure to certify positive definiteness leaves compatibility unknown, not infeasible.',
        forbidden='No normal recomputation,model,target,label,AD,direction construction,parameter point,motion candidate,finite scoring or training.',
        CPU_seconds=180,output_bytes=8<<20,new_model_calls=0,AD=0,updates=0,queued_actions=[]))
    cache={};vectors=[]
    for row in rows:
        path=row['binding']['path']
        if path not in cache:
            with np.load(path,allow_pickle=False) as z:cache[path]={k:z[k].copy() for k in z.files}
        blocks=[cache[path][k] for k in row['keys']]
        require([x.shape for x in blocks]==[(24,65),(24,64)] and all(np.isfinite(x).all() for x in blocks),'Complete finite old normal arrays')
        vectors.append([F.from_float(float(v)) for x in blocks for v in x.ravel()])
    dot=lambda x,y:sum((a*b for a,b in zip(x,y)),F(0))
    A=[[F(q) for q in row] for row in old['Gram_exact']]
    B=[[dot(vectors[i],vectors[j]) for j in (11,12)] for i in range(11)]
    C=[[F(0)]*2 for _ in range(2)]
    for i in range(2):
        for j in range(i+1):C[i][j]=C[j][i]=dot(vectors[11+i],vectors[11+j])
    X=[solve_exact(A,[r[j] for r in B]) for j in range(2)]
    S=[[C[i][j]-sum((B[k][i]*X[j][k] for k in range(11)),F(0)) for j in range(2)] for i in range(2)]
    require(S[0][1]==S[1][0] and all(sum((a*x for a,x in zip(row,X[j])),F(0))==B[i][j] for i,row in enumerate(A) for j in range(2)),'Exact symmetric Schur and solve residuals')
    determinant=S[0][0]*S[1][1]-S[0][1]*S[1][0];pd=S[0][0]>0 and determinant>0
    full=[a+b for a,b in zip(A,B)]+[[B[i][j] for i in range(11)]+C[j] for j in range(2)]
    norm=np.sqrt(np.array([float(full[i][i]) for i in range(13)]));normalized=np.array([[float(x) for x in row] for row in full])/(norm[:,None]*norm[None,:])
    geometry=dict(status='THIRTEEN_SAVED_NORMALS_PD_COMMON_STRICT_DESCENT_EXISTS' if pd else 'FULL13_PD_UNCERTIFIED_COMPATIBILITY_UNKNOWN',
        row_order=[r['name'] for r in rows],parameter_coordinates=3096,old_Gram_entries_reused=121,new_unique_exact_products=25,
        B_exact=[[str(x) for x in row] for row in B],C_exact=[[str(x) for x in row] for row in C],
        A_inverse_B_columns_exact=[[str(x) for x in col] for col in X],Schur_exact=[[str(x) for x in row] for row in S],
        Schur_determinant_exact=str(determinant),Schur_diagonal_positive=[S[i][i]>0 for i in range(2)],Schur_determinant_positive=determinant>0,
        Schur_residual_norm_fractions=[float(S[i][i]/C[i][i]) for i in range(2)],
        full13_Gram_exact=[[str(x) for x in row] for row in full],full13_positive_definite=pd,
        saved_gradient_rank=13 if pd else None,normalized_Gram_condition=float(np.linalg.cond(normalized)),
        implication='Full row rank13 makes the linear map G:R3096->R13 surjective, so an all-negative13-vector is attainable. Existence only; no parameter direction is computed.',
        old_plane_conflict_preserved=True,common_strict_descent_exists_in_full_saved_gradient_space=pd,
        complete76_feasibility='UNKNOWN',remaining_unmeasured_original_coordinates=63,
        model_derivative_precision_not_proved_by_exact_arithmetic=True,direction_constructed=False,parameter_point_created=False)
    bounded_json(OUT/'full13_exact_geometry_v1.json',geometry)
    for b in bindings:require(file_binding(b['path'])==b,'Frozen input hashes preserved')
    require('torch' not in sys.modules and time.monotonic()-started<180,'CPU bounded without model imports')
    result=dict(status=geometry['status'],common_strict_descent_in_full_saved_gradient_space=pd,
        actual_model_full_quality='NOT_EVALUATED',old_plane_only_infeasible=True,full_parameter_space_infeasible=False,
        old_Gram_entries_reused=121,new_unique_exact_products=25,unique_gradient_archives_reused=len(cache),
        CPU_seconds=time.monotonic()-started,new_model_calls=0,new_sampling=0,new_parameter_VJPs=0,AD=0,updates=0,target_or_label_payload_reads=0,
        new_direction_constructed=False,parameter_or_motion_candidate_created=False,training_admitted=False,
        source_bindings=[file_binding(OUT/'frozen_plan_v1.json'),file_binding(OUT/'full13_exact_geometry_v1.json')],queued_actions=[])
    bounded_json(OUT/'CPU_result_v1.json',result)
    print(json.dumps(result));print(dict(Schur_fractions=geometry['Schur_residual_norm_fractions'],normalized_condition=geometry['normalized_Gram_condition']))


if __name__=='__main__':main()
