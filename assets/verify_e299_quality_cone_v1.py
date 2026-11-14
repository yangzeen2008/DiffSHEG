"""File-only independent scalar reproduction of numerical derivative/dual facts."""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
NS='logs/e299_quality_directions_20261014'
def require(x,m):
    if not x:raise ValueError(m)
def main():
    started=time.monotonic();r=load(NS+'/author_review_r2.json');m=load(NS+'/metrics_native_review_r2.json')
    require(m==load(NS+'/metrics_native_v1.json'),'Repaired CPU metrics exact original output')
    basis=load('logs/e299_quality_direction_basis_20261014/basis_review_v1.json')
    names=r['direction_order'];keys=r['metric_order'];checks=0;max_error=0.;reviews={}
    f=basis['exact_full_parameter_directional_losses']['CFM'];j=basis['exact_full_parameter_directional_losses']['joint']
    fn=math.sqrt(math.fsum(v*v for v in f));jn=math.sqrt(math.fsum(v*v for v in j));f=[v/fn for v in f];j=[v/jn for v in j]
    for tag,h in [('h',1e-4),('half_h',5e-5)]:
        D=[];conditioned=[]
        for i,key in enumerate(keys):
            row=[]
            for q,name in enumerate(names):
                value=(m['profiles'][f'{name}_{tag}_plus'][key]-m['profiles'][f'{name}_{tag}_minus'][key])/(2*h)
                error=abs(value-r['central_difference_matrices'][tag][i][q]);max_error=max(max_error,error);checks+=1
                require(error<=1e-12+1e-10*abs(value),'Every numerical derivative from actual metric files')
                row.append(value)
            norm=math.sqrt(math.fsum(v*v for v in row));conditioned.append([v/(norm if norm else 1.) for v in row]);D.append(row)
        solution=r['cone_solutions'][tag];algorithms={}
        for method,sol in solution['algorithms'].items():
            z=sol['z'];tau=sol['common_loss_margin']
            inequalities=[math.fsum(a*b for a,b in zip(row,z)) for row in conditioned]
            inequalities += [math.fsum(a*b for a,b in zip(f,z))+tau,math.fsum(a*b for a,b in zip(j,z))+tau]
            require(all(-1.-1e-9<=v<=1.+1e-9 for v in z) and -.0-1e-9<=tau<=1.+1e-9,'Diagnostic solution box')
            require(max(inequalities)<=1e-8,'Every full quality/loss primal inequality')
            lam=sol['inequality_multipliers'];require(len(lam)==175 and min(lam)>=-1e-12,'Nonnegative complete dual inequality weights')
            residual=[math.fsum(lam[i]*conditioned[i][q] for i in range(173))+lam[-2]*f[q]+lam[-1]*j[q] for q in range(3)]
            weight=lam[-2]+lam[-1];bound=math.fsum(abs(v) for v in residual)/weight if weight>0 else None
            algorithms[method]=dict(complete_primal_maximum=max(inequalities),common_loss_margin=tau,
                loss_weight=weight,dual_residual=residual,numerical_margin_upper=bound,
                numerical_zero_margin_certificate=bool(bound is not None and bound<=1e-8 and tau<=1e-8))
        reviews[tag]=dict(algorithms=algorithms,quality_derivative_rows=173,
            both_zero_margin_certificates=all(v['numerical_zero_margin_certificate'] for v in algorithms.values()))
    require(checks==1038,'All two-resolution/all-metric/all-direction matrix entries')
    stable=r['all_numerical_derivatives_stable'];zero=all(v['both_zero_margin_certificates'] for v in reviews.values())
    if stable and zero:status='FILE_ONLY_REPRODUCED_LOCAL_FINITE_MATRIX_ZERO_MARGIN_CERTIFICATE'
    elif not stable:status='DERIVATIVE_STABILITY_UNRESOLVED_NO_EXACT_DIRECTION_CLAIM'
    else:status='FILE_ONLY_NUMERICAL_MATRIX_AND_PRIMAL_REPRODUCED'
    result=dict(status=status,source_binding=binding('assets/verify_e299_quality_cone_v1.py'),
        inputs=[binding(NS+'/'+name) for name in ('author_review_r2.json','metrics_native_review_r2.json','metrics_native_v1.json','cone_plan_v1.json')],
        complete_central_derivative_entries=checks,max_derivative_formula_error=max_error,independent_scalar_reviews=reviews,
        numerical_derivative_stability_passed=stable,all_two_method_two_resolution_zero_margin_certificates=zero,
        finite_difference_matrix_NOT_exact_parameter_Jacobian=True,scope_is_three_directions_NOT_full_parameter_space=True,
        local_derivative_or_matrix_proof_NOT_finite_quality_or_segment_curvature_guarantee=True,
        torch_imported='torch' in sys.modules,GPU=False,parameter_updates=0,quality='NOT_EVALUATED',training_admitted=False,
        independent_researcher=False,wall_seconds=time.monotonic()-started)
    require(not result['torch_imported'],'Pure scalar/file review')
    with (ROOT/NS/'cone_file_review_v1.json').open('x',encoding='utf8',newline='\n') as file:
        json.dump(result,file,sort_keys=True,separators=(',',':'),allow_nan=False);file.write('\n')
    print(json.dumps(dict(status=status,review=reviews,binding=binding(NS+'/cone_file_review_v1.json'))))
if __name__=='__main__':main()
