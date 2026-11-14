"""Finite source/material check before actual CFM/B1 GPU zero-update run."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e296_original_cfm_B1_v1 as p


def main():
    protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'First-run preparation only')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes())
    forbidden=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute)
               and n.attr in ('step','backward','Adam','SGD','clip_grad_norm_')]
    p.require(not forbidden,'No optimizer or accumulation path')
    p.require(protocol['VJP_order']==['original_CFM','B1_centered_auxiliary','B1_right_fingers_energy']
              and protocol['expected_actual_field_calls']==3*800+2*800+1
              and protocol['auxiliary_coefficient']==.125,'Predeclared original/buffer/auxiliary case')
    p.require(3*156042224*8<protocol['map_export_bytes'],'Full three maps fit the original cap')
    p.require(protocol['owner_seconds']==1200 and protocol['worker_seconds']==1080
              and protocol['field_cap']==6400,'Same bounded lifecycle contract')
    for row in protocol['materials']+protocol['protected']:
        p.verify({key:row[key] for key in ('binding','identity')})
    historical=json.loads((ROOT/'logs/e284_original_two_fresh_branch_cold_reference_20261014/worker_cold_result.json').read_bytes())
    p.require(protocol['historical_CFM_terms']==historical['original_CFM_terms']['combined']
              and len(protocol['historical_CFM_terms'])==10 and
              protocol['historical_CFM_digest']==historical['gradient_digests']['original_combined'],
              'Original full loss and gradient reference pinned')
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    materials={row['role']:row['binding']['path'] for row in protocol['materials']}
    with np.load(ROOT/materials['raw_B0'],allow_pickle=False) as z:
        p.require(z['ordinary'].dtype==np.float64 and z['ordinary'].shape==(1,60,192),'True full B0 output')
    with np.load(ROOT/materials['historical_CFM_raw'],allow_pickle=False) as z:
        for row in historical['buffer_layout']:
            b0=z['buffer_B0_'+row['name']];b1=z['buffer_combined_B1_'+row['name']]
            p.require(list(b0.shape)==list(b1.shape)==row['shape'],'All eight saved B0/B1 shapes')
            if row['name'].endswith('num_batches_tracked'):p.require(int(b1)-int(b0)==1,'True historical one-forward B1')
    report=dict(status='PASS_PREPARED_REAL_CFM_B1_SOURCE_INPUT_SCOPE',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e296_prepared_v1.py')['binding'],
        input_reference='Actual prior complete original CFM scalar/gradient digest/B1 and raw B0',
        new_parameter_VJPs_completed=0,GPU=False,optimizer_updates=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))


if __name__=='__main__':main()
