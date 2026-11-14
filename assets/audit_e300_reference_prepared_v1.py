"""CPU frozen source/model/ownership scope check before the actual reference run."""
from pathlib import Path
import ast,copy,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e300_physical_reference_v1 as p
def main():
    protocol=p.load('protocol_v1.json');p.check(protocol)
    p.require(not (p.OUT/'run_consumed_v1.json').exists(),'Unconsumed single owned reference run')
    original=ast.parse((ROOT/'models/transformer.py').read_bytes());changes=[]
    for label,lines in [('current_condition',[799]),('complete_condition',[799,806])]:
        expected=copy.deepcopy(original);found=[]
        class Rewrite(ast.NodeTransformer):
            def visit_Call(self,node):
                self.generic_visit(node)
                if node.lineno in lines and isinstance(node.func,ast.Attribute) and node.func.attr=='detach':
                    found.append(node.lineno);return node.func.value
                return node
        expected=Rewrite().visit(expected);actual=ast.parse((ROOT/protocol['reference_sources'][label]).read_bytes())
        p.require(sorted(found)==lines and ast.dump(expected,include_attributes=False)==ast.dump(actual,include_attributes=False),
            'Exact complete real-source AST changes only')
        changes.append(dict(model=label,removed_detach_original_lines=lines))
    tree=ast.parse((ROOT/p.SOURCE).read_bytes())
    bad=[v.attr for v in ast.walk(tree) if isinstance(v,ast.Attribute) and v.attr in ('step','backward','Adam','SGD','clip_grad_norm_')]
    p.require(not bad,'No optimizer or parameter step in actual worker')
    p.require(protocol['expected_internal_prefix_grad_flags']==[False,True,True,True]
        and protocol['map_export_bytes']==4<<30 and protocol['energy_derivative_abs']==1e-7
        and protocol['energy_derivative_rel']==1e-4,'Generated-prefix semantics and original numeric derivative gate')
    for row in protocol['materials']+protocol['protected']:p.verify({k:row[k] for k in ('binding','identity')})
    report=dict(status='PASS_PREPARED_REAL_SOURCE_REFERENCE_PARITY_AND_PHYSICAL_VJPS',
        protocol_binding=p.snapshot(p.NS+'/protocol_v1.json')['binding'],source_binding=p.snapshot('assets/audit_e300_reference_prepared_v1.py')['binding'],
        AST_changes=changes,actual_field_calls_NOT_yet_made=True,model_updates=0,training_admitted=False)
    print(json.dumps(dict(status=report['status'],binding=p.save('prepared_CPU_review_v1.json',report))))
if __name__=='__main__':main()
