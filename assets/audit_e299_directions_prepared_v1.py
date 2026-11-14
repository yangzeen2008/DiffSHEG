"""Source/material review for finite inference with zero committed updates."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e299_quality_directions_v1 as p


def main():
    protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'First finite inference only run')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes())
    forbidden=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and
        n.attr in ('step','backward','Adam','SGD','add_','clip_grad_norm_')]
    p.require(not forbidden,'No optimizer/step or in-place source parameter update')
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_reparametrize_module']
    p.require(len(calls)==1 and {k.arg:ast.literal_eval(k.value) for k in calls[0].keywords}==dict(tie_weights=True,strict=True),
              'Actual bound native strict temporary state context')
    p.require(protocol['committed_model_updates']==0 and protocol['parameter_VJPs']==0
        and protocol['expected_actual_field_calls']==10400 and not protocol['candidate_checkpoints_written'],
        'Exact finite inference/no commit scope')
    for row in protocol['materials']+protocol['protected']:
        p.verify({k:row[k] for k in ('binding','identity')})
    proposals=[x for x in protocol['materials'] if x['role'].startswith('basis_')]
    p.require(len(proposals)==3 and all(x['binding']['bytes']==156042224*8 for x in proposals),'Full actual proposal vectors')
    report=dict(status='PASS_PREPARED_THREE_DIRECTION_NATIVE_NUMERICAL_PROBE',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e299_directions_prepared_v1.py')['binding'],
        source_parameter_updates=False,temporary_parameter_points=True,optimizer_step=False,
        numerical_epsilons=[1e-4,5e-5],steps_fitted=False,derivative_probe_NOT_training_candidate=True,new_actual_field_calls=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))


if __name__=='__main__':main()
