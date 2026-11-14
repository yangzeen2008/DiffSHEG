"""Read-only source/material review before the one actual GPU diagnostic."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e294_real_activity_pullback_v1 as p


def main():
    protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Review before first run')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes())
    forbidden=[node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)
        and node.attr in ('step','backward','Adam','SGD','clip_grad_norm_')]
    p.require(not forbidden,'No optimizer construction/step, accumulation or clipping path')
    names={node.name for node in tree.body if isinstance(node,ast.FunctionDef)}
    p.require({'prepare','run','worker','resource_preflight'}<=names,'Separate finite lifecycle functions')
    order=protocol['VJP_order'];p.require(order==['original','projected','energy'],'Fixed three parameter directions')
    p.require(protocol['expected_actual_field_calls']==800+800+3*800
              and protocol['field_cap']==6400 and protocol['map_export_bytes']==4<<30,
              'Finite four-window calls and map cap')
    p.require(3*156042224*8<protocol['map_export_bytes'],'All full Double maps fit budget')
    for row in protocol['materials']+protocol['protected']:
        p.verify({key:row[key] for key in ('binding','identity')})
    sys.path.insert(0,str(ROOT/'.venv/Lib/site-packages'));import numpy as np
    paths={x['role']:x['binding']['path'] for x in protocol['materials']}
    keys=protocol['design']['gradient_keys'];fr=protocol['finger_row']
    with np.load(ROOT/paths['base_arrays'],allow_pickle=False) as a, np.load(ROOT/paths['projection_arrays'],allow_pickle=False) as b, np.load(ROOT/paths['raw_outputs'],allow_pickle=False) as c:
        original=a[keys['original_E292']];projected=b[keys['projected']];support=b[keys['energy']]
        archived=c['initial_cold_start_commit']
        p.require(all(x.shape==(1,60,192) and x.dtype==np.float64 and np.isfinite(x).all()
                      for x in (original,projected,archived)),'Full native arrays')
        p.require(support.shape==(1,60,len(fr['coordinates'])) and
                  fr['start']==0 and fr['stop']==60 and fr['group']=='right_fingers','Native complete constraint support')
        energy=np.zeros_like(original);energy[:,:,fr['coordinates']]=support
        before=float(np.sum(energy*original));after=float(np.sum(energy*projected))
        p.require(before>0 and abs(after)<1e-12,'Already reviewed output correction; no new selection')
    report=dict(status='PASS_PREPARED_REAL_ACTIVITY_PULLBACK_CPU_SOURCE_INPUT_REVIEW',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e294_prepared_v1.py')['binding'],
        no_optimizer_path=True,full_arrays_verified=True,output_pairings=dict(original=before,projected=after),
        GPU=False,model_loaded=False,optimizer_updates=0,full_parameter_VJPs_completed=0,
        current_real_scientific_question='Does the output constraint survive actual J.T pullback?',
        training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))


if __name__=='__main__':main()
