"""Source-matched actual transformer graph reference; remove one FM detach only.

Compiles but does not import/run the network. Original production source stays
byte-identical. Forward values must later be verified with actual GPU inference.
"""
from pathlib import Path
import ast,copy,json,sys,time
ROOT=Path(__file__).absolute().parents[1];sys.path.insert(0,str(ROOT))
from assets.audit_e297_activity_interval_v1 import binding,load
NS='logs/e299_quality_directions_20261014'
TARGET='assets/diagnostic_transformer_forward_condition_reference_e299_v1.py'
def main():
    started=time.monotonic();target=ROOT/TARGET;assert not target.exists()
    protocol=load(NS+'/protocol_v1.json');row=next(x for x in protocol['sources'] if x['binding']['path']=='models/transformer.py')
    original=binding('models/transformer.py');assert original==row['binding']
    configrow=next(x for x in protocol['materials'] if x['role']=='config');config=load(configrow['binding']['path'])
    assert config['fm_expression_condition']=='x0' and config['fm_prefix_condition']
    text=(ROOT/'models/transformer.py').read_text(encoding='utf8')
    needle='expr_cond = (expression - t_expand * exp_noise_t).detach()';assert text.count(needle)==1
    reference='# Diagnostic source-matched FM physical-gradient reference.\n# Original training detach policy remains in models/transformer.py.\n# This module is not imported by production; real forward parity is pending.\n'+text.replace(needle,'expr_cond = (expression - t_expand * exp_noise_t)',1)
    tree=ast.parse(text);expected=copy.deepcopy(tree);modified=[]
    for node in ast.walk(expected):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expr_cond' for t in node.targets):
            value=node.value
            if isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and value.func.attr=='detach' and isinstance(value.func.value,ast.BinOp):
                names={v.id for v in ast.walk(value.func.value) if isinstance(v,ast.Name)}
                if names=={'expression','t_expand','exp_noise_t'}:
                    modified.append(node.lineno);node.value=value.func.value
    assert modified==[799]
    assert ast.dump(ast.parse(reference),include_attributes=False)==ast.dump(expected,include_attributes=False)
    compile(reference,TARGET,'exec')
    with target.open('x',encoding='utf8',newline='\n') as file:file.write(reference)
    assert binding('models/transformer.py')==original and 'torch' not in sys.modules and 'models' not in sys.modules
    result=dict(status='COMPILED_SOURCE_MATCHED_FULL_FORWARD_CONDITION_REFERENCE_NOT_EXECUTED',
        original_model_binding=original,reference_binding=binding(TARGET),config_binding=configrow['binding'],
        creator_binding=binding('assets/prepare_e299_full_forward_reference_v1.py'),
        AST_only_change='Remove FM-x0 expression-condition detach at original line799; all other executable AST exact',
        actual_source_branch='fm_expression_condition=x0, fm_prefix_condition=True; sqrt_alphas=None FM path',
        original_training_gradient_policy_unchanged=True,known_GT_detach_unchanged=True,DDPM_and_velocity_branches_unchanged=True,
        forward_value_identity_is_inference_NOT_actual_GPU_parity=True,
        real_GPU_forward_parity=False,new_parameter_gradient_measured=False,model_loaded=False,GPU=False,optimizer_updates=0,
        prospective_next='Same E9/B1/input/seed real no-grad/full-output parity, followed by full physical-energy parameter VJP '
            'with retained FM expression-condition dependencies and three-direction finite-difference agreement. '
            'No default inference/training change and no learning step.',
        training_admitted=False,quality='NOT_EVALUATED',wall_seconds=time.monotonic()-started)
    with (ROOT/NS/'full_forward_reference_prepared_v1.json').open('x',encoding='utf8',newline='\n') as file:
        json.dump(result,file,sort_keys=True,separators=(',',':'),allow_nan=False);file.write('\n')
    print(json.dumps(dict(status=result['status'],reference=result['reference_binding'],review=binding(NS+'/full_forward_reference_prepared_v1.json'))))
if __name__=='__main__':main()
