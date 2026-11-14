"""File-only parameter branch support of the three actual numerical directions."""
from pathlib import Path
import json,math,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
NS='logs/e299_quality_directions_20261014'
def main():
    started=time.monotonic();basis=load('logs/e299_quality_direction_basis_20261014/basis_review_v1.json')
    source=load('logs/e296_original_cfm_B1_20261014/worker_result_v1.json');layout=source['named_layout']
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    result={};N=0
    for direction in basis['directions']:
        b=direction['binding'];assert binding(b['path'])==b
        terms={};counts={};nonzero={}
        with (ROOT/b['path']).open('rb') as file:
            for row in layout:
                branch=row['name'].split('.')[0];xs=np.fromfile(file,dtype=np.float64,count=row['count'])
                assert xs.size==row['count'] and np.isfinite(xs).all()
                terms.setdefault(branch,[]).append(float(np.sum(xs*xs)));counts[branch]=counts.get(branch,0)+xs.size
                nonzero[branch]=nonzero.get(branch,0)+int(np.count_nonzero(xs))
            assert file.read(1)==b''
        squares={k:math.fsum(v) for k,v in terms.items()};total=math.fsum(squares.values());assert math.isclose(total,1,abs_tol=1e-12)
        result[direction['name']]=dict(branch_squared_norm=squares,branch_coordinate_counts=counts,branch_nonzero_coordinate_counts=nonzero)
        N+=sum(counts.values())
    assert N==3*156042224 and result['B1_activity']['branch_squared_norm']['encoder_exp']==0
    assert result['joint_Adam']['branch_squared_norm']['encoder_exp']>0 and result['B1_centered']['branch_squared_norm']['encoder_exp']>0
    report=dict(status='FILE_ONLY_EXPRESSION_BRANCH_SUPPORT_MATCHES_STOP_GRADIENT_BOUNDARY',
        source_binding=binding('assets/audit_e299_basis_branch_support_v1.py'),
        basis_binding=binding('logs/e299_quality_direction_basis_20261014/basis_review_v1.json'),
        direction_bindings=[row['binding'] for row in basis['directions']],complete_coordinates=N,support=result,
        interpretation='Original activity VJP direction has no expression-branch parameter support, '
            'while actual joint and centered parameter perturbations do. Consistent with detached expression conditioning; '
            'does not isolate all causes of numerical/VJP disagreement.',
        no_network_or_gradient_computation=True,torch_imported='torch' in sys.modules,GPU=False,parameter_updates=0,
        training_admitted=False,wall_seconds=time.monotonic()-started)
    with (ROOT/NS/'branch_support_review_v1.json').open('x',encoding='utf8',newline='\n') as file:
        json.dump(report,file,sort_keys=True,separators=(',',':'),allow_nan=False);file.write('\n')
    print(json.dumps(dict(status=report['status'],support=result,binding=binding(NS+'/branch_support_review_v1.json'))))
if __name__=='__main__':main()
