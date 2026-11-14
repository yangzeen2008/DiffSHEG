"""Independent integer Gram/determinants and native exit for one3-VJP attempt."""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import argparse
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import run_c010_shared_range_v1 as R
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');receipt=R.read(a/'worker_owner_receipt_v1.json');life=R.read(a/'lifecycle_v1.json')
    completion=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');r=R.read(a/'CPU_readback_v1.json')
    require(life['failure'] is None and life['resources_closed'] and completion['resources_closed'] and not life['remaining_job_PIDs'],'Complete original lifecycle')
    alive={name:Identity(**ident).alive() for name,ident in [('owner',token['owner']),('worker',receipt['child'])]}
    require(not any(alive.values()) and receipt['return_code']==0,'Exact owner and worker exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:require(str(exc).endswith(': 2'),'Owned Job absent with ERROR_FILE_NOT_FOUND')
    else:job.close();raise ValueError('Owned Job still exists')
    require(w['fields']==7200 and w['model_parameter_VJPs']==w['opened_TRAIN_label_payload_reads']==3 and w['all_states_unchanged']
        and w['committed_updates']==w['parameter_perturbations']==0,'Exactly three immutable parameter gradients')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen sources preserved')
    bounded_json(root/'native_exit_audit_v1.json',dict(status='SHARED_RANGE_COMPLETE_NATIVE_EXIT_AND_SOURCES_PASS',fields=7200,new_parameter_VJPs=3,committed_updates=0,
        resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=2,frozen_source_count=len(p['source_bindings']),
        source_bindings=[file_binding(a/n) for n in ('owner_token_v1.json','worker_owner_receipt_v1.json','lifecycle_v1.json','completion_v1.json')]))
    if r['geometry'] is None:
        bounded_json(root/'independent_geometry_readback_v1.json',dict(status='GEOMETRY_NOT_ADMITTED_WITNESS_UNRESOLVED',new_model_calls=0,new_AD=0,
            source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json')]))
        print(dict(status=r['status'],resources_closed=True));return
    geometry=r['geometry'];vectors=[];bindings=[p['Wayne_range_binding']]+[row['gradient_binding'] for row in w['derivatives']]
    for i,b in enumerate(bindings):
        require(file_binding(b['path'])==b,'Original full vector bytes')
        with np.load(b['path'],allow_pickle=False) as z:
            keys=('range_DC','range_AC') if i==0 else ('DC','AC')
            values=np.concatenate([z[k].astype(np.float64).ravel() for k in keys])
        require(len(values)==3096 and np.isfinite(values).all(),'All3096 coordinates')
        ratios=[float(v).as_integer_ratio() for v in values];den=max(q for _,q in ratios)
        integers=[num*(den//q) for num,q in ratios];vectors.append((integers,den))
    gram=[[F(sum(x*y for x,y in zip(vectors[i][0],vectors[j][0])),vectors[i][1]*vectors[j][1]) for j in range(4)] for i in range(4)]
    require(gram==[[F(v) for v in row] for row in geometry['Gram_exact']],'Independent common-denominator integer Gram agrees exactly')
    minors=[]
    for n in range(1,5):
        determinant=F(0)
        for perm in permutations(range(n)):
            term=F(1)
            for i,j in enumerate(perm):term*=gram[i][j]
            sign=(-1)**sum(perm[i]>perm[j] for i in range(n) for j in range(i+1,n));determinant+=sign*term
        minors.append(determinant)
    positive=all(x>0 for x in minors);mean_norm2=sum((x for row in gram for x in row),F(0))/16
    numerators=[-sum(row,F(0))/4 for row in gram]
    require(positive==geometry['saved_Gram_positive_definite'] and str(mean_norm2)==geometry['equal_source_mean_squared_norm_exact']
        and numerators==list(map(F,geometry['equal_source_mean_pairing_numerators_exact'])),'Independent minors and equal-source mean signs')
    result=dict(status='INDEPENDENT_INTEGER_GRAM_AND_DETERMINANTS_CONFIRMED',leading_principal_minors_exact=[str(x) for x in minors],
        saved_Gram_positive_definite=positive,equal_source_mean_improves_all_four=all(x<0 for x in numerators),
        exact_mean_pairing_signs=[-1 if x<0 else 1 if x>0 else 0 for x in numerators],
        common_strict_range_descent=geometry['common_strict_range_descent'],other_quality_feasibility='UNKNOWN',
        new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json')]+bindings)
    bounded_json(root/'independent_geometry_readback_v1.json',result)
    print(dict(status=result['status'],mean_improves_all=result['equal_source_mean_improves_all_four'],common_range=result['common_strict_range_descent'],resources_closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
