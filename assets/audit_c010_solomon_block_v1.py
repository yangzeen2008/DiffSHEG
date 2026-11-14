"""Native closure plus independent exact new-row Gram and witness dot sums."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import sys
import math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob
from assets import run_c010_solomon_block_parameter_v1 as R


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');exit=R.read(a/'worker_owner_receipt_v1.json');life=R.read(a/'lifecycle_v1.json')
    completion=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');result=R.read(a/'CPU_readback_v1.json')
    alive={key:Identity(**value).alive() for key,value in [('owner',token['owner']),('worker',exit['child'])]}
    require(not any(alive.values()) and life['resources_closed'] and not life['remaining_job_PIDs'] and completion['resources_closed'] and exit['return_code']==0,'Native owner/worker identities exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:require(str(exc).endswith(': 2'),'Kernel Job absent with error2')
    else:job.close();raise ValueError('Original Job still exists')
    require(w['fields']==2400 and w['model_parameter_VJPs']==1 and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==0,'Exactly one immutable normal')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen code and old inputs unchanged')
    bounded_json(root/'native_exit_audit_v1.json',dict(status='SOLOMON_SINGLE_NORMAL_NATIVE_EXIT_PASS',fields=2400,AD=1,updates=0,resources_closed=True,
        original_process_identities_alive=alive,kernel_job_open_error=2,frozen_source_count=len(p['source_bindings'])))
    geometry=result['geometry']
    if geometry is None:
        print(dict(status=result['status'],resources_closed=True));return
    inventory=R.read(p['ten_registry_binding']['path']);vectors=[]
    for b,keys in [(r['binding'],r['keys']) for r in inventory['rows']]+[(w['gradient_binding'],['DC','AC'])]:
        require(file_binding(b['path'])==b,'Saved complete vector binding')
        with np.load(b['path'],allow_pickle=False) as z:values=np.concatenate([z[k].astype(np.float64).ravel() for k in keys])
        ratios=[float(v).as_integer_ratio() for v in values];den=max(q for _,q in ratios)
        vectors.append(([num*(den//q) for num,q in ratios],den,values))
    integer_dot=lambda u,v:F(sum(x*y for x,y in zip(u[0],v[0])),u[1]*v[1])
    cross=[integer_dot(vectors[-1],v) for v in vectors[:-1]];squared=integer_dot(vectors[-1],vectors[-1])
    require(cross==list(map(F,geometry['cross_exact'])) and squared==F(geometry['new_squared_norm_exact']),'Independent integer11 new dot products exact')
    A=[[F(q) for q in row] for row in inventory['Gram_exact']];x=list(map(F,geometry['old_block_solution_exact']))
    require(all(sum((v*y for v,y in zip(row,x)),F(0))==b for row,b in zip(A,cross)),'Independent exact Schur solve residual zero')
    schur=squared-sum((v*y for v,y in zip(cross,x)),F(0));require(schur==F(geometry['Schur_exact']),'Independent Schur identity')
    slopes=[]
    if 'unit_witness_binding' in geometry:
        b=geometry['unit_witness_binding'];require(file_binding(b['path'])==b,'Existence witness intact')
        with np.load(b['path'],allow_pickle=False) as z:d=np.concatenate([z[k].ravel() for k in ('DC','AC')])
        require(abs(math.fsum(float(v)**2 for v in d)-1)<1e-12,'Independent witness norm')
        slopes=[math.fsum(float(v)*float(q) for v,q in zip(row[2],d)) for row in vectors]
        require(all(v<0 for v in slopes) and all(abs(a-b)<1e-10*max(1.,abs(b)) for a,b in zip(slopes,geometry['physical_unit_slopes'])),'All11 actual saved dot signs independently negative')
    bounded_json(root/'independent_geometry_readback_v1.json',dict(status='INDEPENDENT_INTEGER_NEW11_DOTS_EXACT_SCHUR_AND_STRICT_WITNESS_PASS',
        new_exact_products=11,old_Gram_entries_reused=100,Schur_exact=str(schur),strict_witness_physical_slopes=slopes,
        complete76_quality_or_feasibility='NOT_ESTABLISHED',new_model_calls=0,new_AD=0,updates=0,new_target_payload_reads=0,
        source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json'),w['gradient_binding']]))
    print(dict(status='SOLOMON_NORMAL_AND11_ROW_PROOF_AUDITED',strict11=schur>0,resources_closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
