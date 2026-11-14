"""Only new multi-row common-direction solver cases; no old suites/model."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_common_direction_CPU_v1 import solve
from utils.c010_es_owned_process import require,bounded_json,file_binding


def main():
    out=ROOT/'logs/c010_common_direction_solver_CPU_20261026';out.mkdir(exist_ok=False);checks=[]
    d,r=solve(np.diag([10.,1.,2.]))
    require(np.allclose(d,-np.ones(3)/np.sqrt(3),rtol=0,atol=1e-12),'Row scaling does not replace geometric criterion');checks.append('orthogonal_scaled_rows')
    d,r=solve(np.array([[1.,0.],[.8,.6]]))
    require(np.allclose(d,np.array([-1.,-1/3])/np.sqrt(1+1/9),atol=1e-12,rtol=0),'Nonorthogonal two-row exact solution');checks.append('nonorthogonal_active_rows')
    d,r=solve(np.array([[1.,0.,0.],[0.,1.,0.],[.6,.6,np.sqrt(.28)]]))
    require(r['active_constraints']==[0,1] and np.allclose(d,np.array([-1.,-1.,0.])/np.sqrt(2),atol=1e-12,rtol=0),'Inactive row is retained and satisfied');checks.append('inactive_constraint_retained')
    d,r=solve(np.array([[1.,0.],[-1.,0.]]))
    require(d is None and not r['common_descent_infeasible'],'No numeric certificate is not a general infeasibility claim');checks.append('rank_deficient_not_overclaimed')
    bounded_json(out/'CPU_result_v1.json',dict(status='NEW_COMMON_DIRECTION_SOLVER_CPU4_PASS',check_count=4,checks=checks,
        new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_common_direction_CPU_v1.py')]))
    print('NEW_COMMON_DIRECTION_SOLVER_CPU4_PASS')


if __name__=='__main__':main()
