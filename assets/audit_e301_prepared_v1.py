"""CPU source/graph/scope review and freeze before owned multigroup execution."""
from pathlib import Path
import ast,copy,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e301_multigroup_physical_v1 as p

def main():
    protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Unconsumed bounded single run')
    for row in protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    original=ast.parse((ROOT/'models/transformer.py').read_bytes());expected=copy.deepcopy(original);found=[]
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if node.lineno in (799,806) and isinstance(node.func,ast.Attribute) and node.func.attr=='detach':found.append(node.lineno);return node.func.value
            return node
    expected=Rewrite().visit(expected);actual=ast.parse((ROOT/protocol['reference_sources']['complete_condition']).read_bytes())
    p.require(found==[799,806] and ast.dump(expected,include_attributes=False)==ast.dump(actual,include_attributes=False),'Only complete physical dependency source changes')
    tree=ast.parse((ROOT/p.SOURCE).read_bytes());bad=[v.attr for v in ast.walk(tree) if isinstance(v,ast.Attribute) and v.attr in ('step','backward','Adam','SGD','clip_grad_norm_')]
    p.require(not bad and protocol['parameter_VJPs']==5 and protocol['reused_group']=='right_fingers' and not protocol['block_gradients_collected'] and protocol['new_parameter_perturbations']==0,'Five new full supports, original right reuse, no optimizer or perturbations')
    grads=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='grad']
    p.require(len(grads)==2 and any(isinstance(k.value,ast.Compare) for x in grads for k in x.keywords if k.arg=='retain_graph'),'First four parameter VJPs retain shared actual checkpoint graph')
    cpu='assets/audit_e301_multigroup_physical_v1.py';compile((ROOT/cpu).read_bytes(),cpu,'exec')
    plan=dict(status='FROZEN_ALL_SIX_FULL_GROUP_CPU_REVIEW_BEFORE_RESULTS',source_binding=p.snapshot(cpu)['binding'],protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],new_maps=5,reused_maps=1,coordinates_per_map=156042224,arrays=44,expected_checks=36,energy_derivative_abs=1e-7,energy_derivative_rel=1e-4,old_epsilons=[1e-4,5e-5],group_scope='full only, no ten-frame block gradient collection',all_groups_must_pass=True,no_new_candidate=True,CPU_seconds=240,CPU_RSS_bytes=2<<30)
    p.save('CPU_review_plan_v1.json',plan)
    report=dict(status='PASS_PREPARED_ACTUAL_FIVE_GROUP_VJPS',source_binding=p.snapshot('assets/audit_e301_prepared_v1.py')['binding'],protocol_binding=plan['protocol_binding'],complete_reference_AST_changes=found,group_order=protocol['VJP_order'],reused_group='right_fingers',actual_model_calls_NOT_yet_made=True,parameter_updates=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))

if __name__=='__main__':main()
