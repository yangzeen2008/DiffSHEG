"""Reference graph restores both FM current and generated-prefix expression paths."""
from pathlib import Path
import ast,copy,json,sys
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
TARGET='assets/diagnostic_transformer_full_generated_condition_e300_v1.py'
def main():
    target=ROOT/TARGET;assert not target.exists()
    previous=load('logs/e299_quality_directions_20261014/full_forward_reference_prepared_v1.json')
    assert binding(previous['original_model_binding']['path'])==previous['original_model_binding']
    assert binding(previous['reference_binding']['path'])==previous['reference_binding']
    source=(ROOT/'models/transformer.py').read_text(encoding='utf8')
    first='expr_cond = (expression - t_expand * exp_noise_t).detach()';second="expression_y['gt'].detach(),"
    assert source.count(first)==source.count(second)==1
    text='# Source-matched physical gradient reference, no production integration.\n# FM current expression and same-model generated expression prefix are live.\n'+source.replace(first,'expr_cond = (expression - t_expand * exp_noise_t)',1).replace(second,"expression_y['gt'],",1)
    expected=copy.deepcopy(ast.parse(source));found=[]
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self,node):
            self.generic_visit(node)
            if node.lineno in (799,806) and isinstance(node.func,ast.Attribute) and node.func.attr=='detach':
                found.append(node.lineno);return node.func.value
            return node
    expected=Rewrite().visit(expected)
    assert sorted(found)==[799,806] and ast.dump(ast.parse(text),include_attributes=False)==ast.dump(expected,include_attributes=False)
    compile(text,TARGET,'exec')
    with target.open('x',encoding='utf8',newline='\n') as f:f.write(text)
    review=dict(status='SOURCE_MATCHED_CURRENT_AND_GENERATED_PREFIX_CONDITION_REFERENCE_COMPILED_ONLY',
        original_binding=previous['original_model_binding'],single_path_reference_binding=previous['reference_binding'],
        complete_path_reference_binding=binding(TARGET),creator_binding=binding('assets/prepare_e300_history_condition_reference_v1.py'),
        AST_changes_original_lines=[799,806],purpose='Cold full chain has model-generated known prefix, not fixed external GT; '
            'retain its expression dependency in the physical monitoring reference only.',
        training_source_unchanged=True,DDPM_velocity_branches_unchanged=True,
        forward_PARITY_NOT_yet_measured=True,physical_gradients_NOT_yet_measured=True,model_loaded=False,GPU=False,optimizer_updates=0)
    path=ROOT/'logs/e300_reference_source_prepared_20261014';path.mkdir(exist_ok=False)
    with (path/'source_review_v1.json').open('x',encoding='utf8',newline='\n') as f:json.dump(review,f,sort_keys=True,separators=(',',':'));f.write('\n')
    print(json.dumps(dict(status=review['status'],binding=binding('logs/e300_reference_source_prepared_20261014/source_review_v1.json'))))
if __name__=='__main__':main()
