"""Native closure, independent four integer projections and real plane certificate."""
import argparse
from fractions import Fraction as F
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_es_owned_process import require,bounded_json,file_binding,Identity,WindowsJob
from assets import run_c010_certificate_two_v1 as R


def main(root):
    root=Path(root).resolve();a=root/'actual_run';p=R.load(root/'enabled_protocol_v1.json')
    token=R.read(a/'owner_token_v1.json');exit=R.read(a/'worker_owner_receipt_v1.json');life=R.read(a/'lifecycle_v1.json')
    done=R.read(a/'completion_v1.json');w=R.read(a/'worker_result_v1.json');r=R.read(a/'CPU_readback_v1.json')
    alive={key:Identity(**value).alive() for key,value in [('owner',token['owner']),('worker',exit['child'])]}
    require(not any(alive.values()) and life['resources_closed'] and done['resources_closed'] and not life['remaining_job_PIDs'] and exit['return_code']==0,'Exact original identities exited')
    try:job=WindowsJob(token['job_name'],open_existing=True)
    except ValueError as exc:require(str(exc).endswith(': 2'),'Kernel Job absent with error2')
    else:job.close();raise ValueError('Original Job still exists')
    require(w['fields']==4800 and w['model_parameter_VJPs']==w['target_archive_parses']==2 and w['all_states_unchanged'] and w['committed_updates']==w['parameter_perturbations']==0,'Exactly two immutable full graph VJPs')
    for b in p['source_bindings']:require(file_binding(b['path'])==b,'Frozen code and old evidence preserved')
    bounded_json(root/'native_exit_audit_v1.json',dict(status='CERTIFICATE_TWO_NORMALS_NATIVE_EXIT_PASS',fields=4800,AD=2,updates=0,
        resources_closed=True,original_process_identities_alive=alive,kernel_job_open_error=2,frozen_source_count=len(p['source_bindings'])))
    def integers(x):
        ratios=[float(v).as_integer_ratio() for v in x];den=max(q for _,q in ratios)
        return [n*(den//q) for n,q in ratios],den
    points=[]
    for key in ('old_packet_binding','new_packet_binding'):
        b=p[key];require(file_binding(b['path'])==b,'Original point bytes')
        with np.load(b['path'],allow_pickle=False) as z:d=np.concatenate([(z['plus_'+k].astype(np.float64)-z['baseline_'+k].astype(np.float64)).ravel() for k in ('DC','AC')])
        points.append(integers(d))
    checks=0
    for item,row in zip(r['observations'],p['cohort']):
        require(item['identity']==row['identity'] and item['key']==row['cost_key'],'Frozen two-source objective identities')
        b=item['gradient_binding'];require(file_binding(b['path'])==b,'Complete new normal binding')
        with np.load(b['path'],allow_pickle=False) as z:g=np.concatenate([z[k].astype(np.float64).ravel() for k in ('DC','AC')])
        num,den=integers(g)
        for k,(dn,dd) in enumerate(points):
            value=F(sum(u*v for u,v in zip(num,dn)),den*dd)
            require(value==F(item['exact_projections'][k]),'Independent common-denominator projection');checks+=1
    plane=r['real_three_row_certificate'];result=None
    if plane:
        result=plane['result'];rows=plane['rows']
        require(len(rows)==3 and all(x['origin'] in ('known_saved_gradient_projection','new_complete_parameter_normal') for x in rows),'No finite-secant row remains in this certificate')
        if result['feasible']:
            x,y=map(F,result['algebraic_coefficients'])
            for row in rows:require(F(row['A'])*x+F(row['B'])*y<F(row['C']) if row['strict'] else F(row['A'])*x+F(row['B'])*y<=F(row['C']),'Independent mathematical plane witness');checks+=1
        else:
            cert=result['certificate'];coeff=[F(0),F(0)];rhs=F(0);strict=False
            for item in cert['support']:
                row=rows[item['index']];weight=F(item['multiplier']);require(row['key']==item['key'] and weight>=0,'Nonnegative original-row certificate')
                coeff=[v+weight*F(row[k]) for v,k in zip(coeff,('A','B'))];rhs+=weight*F(row['C']);strict=strict or (weight>0 and row['strict']);checks+=1
            require(coeff==[0,0] and str(rhs)==cert['weighted_rhs'] and strict==cert['strict'] and (rhs<0 or (rhs==0 and strict)),'Exact real-row cancellation and contradiction');checks+=1
    bounded_json(root/'independent_real_plane_readback_v1.json',dict(status='FOUR_NEW_INTEGER_PROJECTIONS_AND_REAL_PLANE_CERTIFICATE_PASS',checks=checks,
        projection_products=4,plane_linear_feasible=result['feasible'] if result else None,
        full_parameter_space_feasibility='UNKNOWN',new_model_calls=0,new_AD=0,updates=0,new_target_payload_reads=0,
        source_bindings=[file_binding(__file__),file_binding(a/'CPU_readback_v1.json')]+[o['gradient_binding'] for o in r['observations']]))
    print(dict(status=r['status'],plane_linear_feasible=result['feasible'] if result else None,resources_closed=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);main(parser.parse_args().root)
