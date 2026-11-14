"""Derive a two-source reference-first pipeline without altering executed RK4 math."""
from assets import build_e550_current_gradient_pipeline_v1 as old

ADAPTER='assets/shared_gradient_direction_e560_v1.py'
RUNTIME='assets/shared_gradient_runtime_e560_v1.py'
TARGET='assets/execute_e561_shared_gradient_two_case_v1.py'
SUPPORT='assets/shared_gradient_CPU_support_e560_v1.py'
function=old.function


def translate(text):
    for a,b in (
        ('e550_current_gradient_pipeline_preparation','e560_shared_gradient_pipeline_preparation'),
        ('e551_current_gradient_two_case_response','e561_shared_gradient_two_case_response'),
        ('current_gradient_direction_e550','shared_gradient_direction_e560'),
        ('current_gradient_reference_e550','shared_gradient_reference_e560'),
        ('current_gradient_runtime_e550','shared_gradient_runtime_e560'),
        ('current_gradient_CPU_support_e550','shared_gradient_CPU_support_e560'),
        ('execute_e551_current_gradient_two_case','execute_e561_shared_gradient_two_case'),
        ('preflight_e550_current_gradient','preflight_e560_shared_gradient'),
        ('E551_','E561_'),('E550_','E560_'),
        ("['source_gradient_row']['binding']","['source_gradient_rows'][0]['binding']"),
        ("['source_gradient_binding']","['source_gradient_bindings']")):
        text=text.replace(a,b)
    return text


def build_adapter(binding):
    text=translate(old.build_adapter(binding))
    text=text.replace("row=contract['source_gradient_row']","rows=contract['source_gradient_rows']")
    text=text.replace("contract['source_gradient_rows'][0]['binding']","[r['binding'] for r in contract['source_gradient_rows']]")
    compile(text,ADAPTER,'exec');return text


def build_runtime():
    text=translate(old.build_runtime()).replace('2700','3600').replace("'REFERENCE_CPU':210","'REFERENCE_CPU':450").replace("'REFERENCE_CPU':180","'REFERENCE_CPU':420")
    text=text.replace("plan['source_gradient_rows'][0]['binding']","[r['binding'] for r in plan['source_gradient_rows']]")
    text=text.replace("+270,'Reserve every remaining worker, readback150s and cleanup120s'","+300,'Reserve every remaining worker, readback150s and cleanup150s'")
    start=text.index("    wayne=read(NS+'/Wayne_CPU/case173_and5985_directional_response_v1.json')")
    end=text.index("    return save('independent_two_case_current_gradient_readback_v1.json'",start)
    text=text[:start]+'''    reference=require_reference_closed();products=[];limits=[]
    for label in ('Scott','Wayne'):
        extra=read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')['current_native4_adjoint']
        c.require(extra['status']=='PASS_CURRENT_CASE_NATIVE4_AND_STABLE_PARAMETER_ADJOINT','Both own native2 and full parameter adjoints complete')
        products.append(F(extra['actual_q_dot_JVP_exact']));limits.append(F(extra['self_numeric_limit']))
    total=sum(products,F(0));limit=sum(limits,F(0))+F(reference['self_arithmetic_allowance'])
    c.require(abs(total-F(reference['self_adjoint']))<=limit,'Actual two-case composite matches full actual rounded shared reference')
    save('two_case_native4_combined_adjoint_v1.json',dict(actual_output_product_exact=str(total),actual_output_product=float(total),
        parameter_reference=reference['self_adjoint'],numeric_limit=float(limit),individual_improvements_not_implied=True,
        true_network_derivative_error_not_certified=True,finite_feasibility_unknown=True))
''' +text[end:]
    compile(text,RUNTIME,'exec');return text


def build_worker():
    text=translate(old.build_worker())
    start=text.index("    if phase=='Wayne_CPU':\n        from assets.shared_gradient_reference_e560_v1 import review_native3")
    end=text.index("    result['status']='COMPLETE_ONE_CASE_CURRENT_GRADIENT_RESPONSE'",start)
    text=text[:start]+'''    from assets.shared_gradient_reference_e560_v1 import review_native4
    with np.load(ROOT/plan['native4_array_binding']['path'],allow_pickle=False) as z:q_arrays={k:z[k].copy() for k in z.files}
    result['current_native4_adjoint']=review_native4(np=np,captured=captured,q_arrays=q_arrays,
        seed=read(plan['native4_seed_binding']['path']),packet=read(plan['native4_design_binding']['path'])['cases'][CASE_INDEX[phase]],
        response=result,reference=require_reference_closed(),numeric=plan['native4_numerical_rules'],require=require,case_index=CASE_INDEX[phase])
''' +text[end:]
    text=text.replace("path=plan['source_gradient_rows'][0]['binding']['path']","paths=[r['binding']['path'] for r in plan['source_gradient_rows']]")
    text=text.replace("inputs=[path],outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p!=path]","inputs=paths,outputs=[],denied=[p for p in plan['blocked_parameter_paths'] if p not in paths]")
    text=text.replace("row=plan['source_gradient_row']","rows=plan['source_gradient_rows']").replace('Reference180s','Reference420s')
    marker="    rb=save('actual_full_stable_current_gradient_reference_v1.json',reference);budget()"
    insertion="""    prior=read(plan['prior_shared_review_binding']['path'])
    require(abs(reference['rounded_source_sum_squared_norm']-prior['products']['rounded_sum_norm2'])
        <=reference['source_sum_norm_arithmetic_allowance']+prior['arithmetic_allowances']['rounded_sum_norm2'],
        'Actual rounded shared covector norm reconciles with original full E557 review')
"""
    assert marker in text;text=text.replace(marker,insertion+marker)
    compile(text,TARGET,'exec');return text


def build_support():
    text=translate(old.build_support()).replace('2699','3599').replace('2700','3600')
    compile(text,SUPPORT,'exec');return text
