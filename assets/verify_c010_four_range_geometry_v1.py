"""Only new four-gradient geometry logic fixtures; no sampler or old suites."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.c010_four_range_geometry_v1 import analyze
from utils.c010_es_owned_process import require,bounded_json,file_binding


def main():
    out=ROOT/'logs/c010_four_range_geometry_CPU_20261026';out.mkdir(exist_ok=False);checks=[]
    a=analyze(np.diag([10.,1.,2.,3.]).astype(np.float32))
    require(a['saved_Gram_positive_definite'] and a['equal_source_mean_improves_all_four'],'Orthogonal common and mean descent');checks.append('orthogonal_mean_and_common')
    b=analyze(np.array([[10,0,0,0],[-1,1,0,0],[0,0,1,0],[0,0,0,1]],dtype=np.float32))
    require(b['saved_Gram_positive_definite'] and not b['equal_source_mean_improves_all_four'] and b['equal_source_mean_unit_direction_slopes'][1]>0,'Mean failure is not common infeasibility');checks.append('mean_failure_with_common_descent')
    c=analyze(np.array([[1,0,0,0],[-1,0,0,0],[0,1,0,0],[0,0,1,0]],dtype=np.float32))
    require(not c['saved_Gram_positive_definite'] and c['common_strict_range_descent']=='UNKNOWN_NO_FULL_RANK_CERTIFICATE','Rank-deficient case not overclaimed');checks.append('rank_deficient_kept_unknown')
    bounded_json(out/'CPU_result_v1.json',dict(status='NEW_FOUR_RANGE_GEOMETRY_CPU3_PASS',check_count=3,checks=checks,
        new_model_calls=0,new_AD=0,new_label_payload_reads=0,committed_updates=0,
        source_bindings=[file_binding(__file__),file_binding(ROOT/'utils/c010_four_range_geometry_v1.py')]))
    print('NEW_FOUR_RANGE_GEOMETRY_CPU3_PASS')


if __name__=='__main__':main()
