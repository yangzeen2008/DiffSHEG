"""Only new closed-form budget cases; no old endpoint/interface suite replay."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_interior_direction_v1 import select
from utils.c010_es_owned_process import require,bounded_json,file_binding


def main():
    out=ROOT/'logs/c010_interior_budget_CPU_20261026';out.mkdir(exist_ok=False)
    d=np.array([0.,0.,1.]);normals=np.array([[1.,0.,0.],[0.,1.,0.]])
    checks=[]
    for name,values in [('metric_limited',[.5,1.,2.,-1.,0.]),('normalization_limited',[0.,0.,0.,0.,0.])]:
        metrics={str(i):np.array([-b/2,-b/2,-1.]) for i,b in enumerate(values)}
        candidate,proof=select(d,normals,metrics)
        expected=(1-np.sqrt(.99))/2 if name=='metric_limited' else np.sqrt((1/.99-1)/2)
        require(abs(proof['selected_kappa']-expected)<1e-14 and min(proof['retained_slope_fractions'].values())>=.99
            and np.all(normals@candidate<0),'Independent coefficient and strict inward checks '+name)
        checks.append(name)
    try:select(np.array([1.,0.,0.]),normals,metrics)
    except ValueError:checks.append('non_tangent_source_rejected')
    require(len(checks)==3,'Three new closed-form budget cases')
    bounded_json(out/'CPU_result_v1.json',dict(status='NEW_INTERIOR_RETENTION_BUDGET_CPU3_PASS',checks=checks,check_count=3,
        new_model_calls=0,new_AD=0,new_target_archive_parses=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_interior_direction_v1.py')]))
    print('NEW_INTERIOR_RETENTION_BUDGET_CPU3_PASS')


if __name__=='__main__':main()
