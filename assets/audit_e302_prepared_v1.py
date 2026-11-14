"""Freeze nested higher-order diagnostic before new real parameter outputs."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e302_nested_physical_v1 as p

def main():
    protocol=p.load('protocol_v1.json');p.check(protocol);p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Unconsumed single numerical layer')
    for row in protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());bad=[n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and n.attr in ('step','backward','Adam','SGD','add_','clip_grad_norm_')];p.require(not bad,'No optimizer or in-place source updates')
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_reparametrize_module'];p.require(len(calls)==1 and {k.arg:ast.literal_eval(k.value) for k in calls[0].keywords}==dict(tie_weights=True,strict=True),'Actual native strict temporary parameter context')
    p.require(protocol['new_point_count']==7 and protocol['numerical_epsilons']==[2.5e-5] and protocol['expected_higher_order_checks']==54 and protocol['higher_order_abs']==1e-7 and protocol['higher_order_rel']==1e-4 and protocol['parameter_VJPs']==0,'Frozen next nested layer and original agreement scale')
    cpu='assets/audit_e302_nested_physical_v1.py';compile((ROOT/cpu).read_bytes(),cpu,'exec')
    plan=dict(status='FROZEN_NESTED_SIX_GROUP_HIGHER_ORDER_CPU_REVIEW',source_binding=p.snapshot(cpu)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],formula_coarse='(4 D_half-D_h)/3',formula_fine='(4 D_quarter-D_half)/3',parameter_abs=1e-7,parameter_rel=1e-4,agreement_abs=1e-7,agreement_rel=1e-4,agreement_relative_scale='max(abs(coarse),abs(fine))',all_groups=6,all_directions=3,checks=54,all_checks_must_pass=True,independent_energy_values=19*6,CPU_seconds=180,CPU_RSS_bytes=2<<30,old32_of36_preserved=True,no_old_projection_consumption=True,no_new_candidate=True)
    p.save('CPU_review_plan_v1.json',plan)
    report=dict(status='PASS_PREPARED_NEW_NESTED_REAL_PARAMETER_LAYER',source_binding=p.snapshot('assets/audit_e302_prepared_v1.py')['binding'],protocol_binding=plan['protocol_binding'],actual_new_points_NOT_yet_made=True,new_actual_calls=0,parameter_updates=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))

if __name__=='__main__':main()
