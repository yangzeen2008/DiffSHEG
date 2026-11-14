"""Source/material review for finite inference with zero committed updates."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e307_cached_baseline_point_v1 as p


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
        and protocol['expected_actual_field_calls']==800 and not protocol['candidate_checkpoints_written'],
        'Exact finite inference/no commit scope')
    for row in protocol['materials']+protocol['protected']:
        p.verify({k:row[k] for k in ('binding','identity')})
    proposals=[x for x in protocol['materials'] if x['role'].endswith('_delta')]
    p.require(len(proposals)==1 and all(x['binding']['bytes']==156042224*8 for x in proposals),'Full actual proposal vectors')
    cpu='assets/audit_e307_restored_finite_v1.py';compile((ROOT/cpu).read_bytes(),cpu,'exec')
    p.save('CPU_review_plan_v1.json',dict(status='FROZEN_REAL_SIX_GROUP_FINITE_QUALITY_REVIEW_BEFORE_RESULTS',source_binding=p.snapshot(cpu)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],quality_metrics_per_comparison=173,primary_references=['baseline_B1','archived_original_CFM'],activity_constraints=42,scientific_comparison_tolerance=0,inference_scale=1.0,actual_model_calls=800,parameter_updates=0,training_admitted=False))
    report=dict(status='PASS_PREPARED_ONE_ALL42_RESTORED_NATIVE_FINITE_POINT_NO_COMMIT',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],
        source_binding=p.snapshot('assets/audit_e307_restored_prepared_v1.py')['binding'],
        source_parameter_updates=False,temporary_parameter_points=True,optimizer_step=False,
        evaluation_scale=1.0,scale_fitted=False,new_actual_field_calls=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))


if __name__=='__main__':main()
