"""Prepare a separate schema-first revision; never rerun the consumed output AD."""
from pathlib import Path
import ast,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e565_two_case_mixed5_cotangent_v1 as p
SOURCE='assets/repair_e565_mixed5_postcheck_r2_v1.py'
WORKER='assets/mixed_output_worker_e565_r2_v1.py'
EXECUTOR='assets/execute_e565_two_case_mixed5_cotangent_r2_v1.py'
PREPARER='assets/prepare_e565_two_case_mixed5_cotangent_r2_v1.py'

SCHEMA='''
def validate_design_schema(plan,design,need):
    need(all(k in design for k in ('cases','expected_combined_four_JVP_products_exact','fixed_point_state_hash')), 'Required top-level design fields before any arrays/AD')
    need(len(design['expected_combined_four_JVP_products_exact'])==4 and len(design['cases'])==2,'Exactly four frozen expected combined products')
    need(all(k in plan['numeric_rules'] for k in ('value_abs','value_rel','normal_coordinate_abs','normal_coordinate_rel','primitive_slope_abs','primitive_slope_rel')), 'All original numerical rules')
    for i,case in enumerate(design['cases']):
        need(all(k in case for k in ('case_id','case_index','future_array_bindings','primitive_terms','Float64_case_violation_exact','Float64_case_four_JVP_moments_exact')), 'Every own-case field resolved before AD')
        need(case['case_index']==i and len(case['primitive_terms'])==(2 if i==0 else 3) and len(case['future_array_bindings'])==6 and len(case['Float64_case_four_JVP_moments_exact'])==4,'Own variable-term and four-capture schema')
        for term in case['primitive_terms']:
            need(all(k in term for k in ('key','kind','family','actual_value','reference_cap','actual_signed_Float64_scalar_coefficient','primitive_plus_slopes','current_metric_context')), 'All primitive postcheck fields fixed before AD')
            need(len(term['primitive_plus_slopes'])==4, 'Four original primitive slopes')

'''


def sources():
    worker=(ROOT/'assets/mixed_output_worker_e565_v1.py').read_text('utf8')
    worker=worker.replace("design['expected_combined_JVP_products_exact']","design['expected_combined_four_JVP_products_exact']")
    marker="    design = p.read(plan['design_binding']['path']); rules = plan['numeric_rules']; records = []"
    assert marker in worker;worker=worker.replace(marker,marker+"\n    validate_design_schema(plan,design,need)")
    worker=worker.replace('\n\ndef run(',SCHEMA+'\n\ndef run(',1)
    marker="        actual_scalars = [float(s.detach()) for s in scalar_terms]"
    capture="""
        provisional={}
        for label,r,q,values in zip(('Scott','Wayne'),records,actual,actual_values):
            for key,value in dict(cotangent=q,independent_cotangent=r['analytic']['composite_cotangent'],
                independent_primitive_cotangents=r['analytic']['primitive_cotangents'],original_anchor_committed=r['y'],primitive_values=values).items():provisional[label+'_'+key]=value
        capture_path=p.OUT/'two_case_mixed5_output_cotangent_arrays_v1.npz'
        with capture_path.open('xb') as f:np.savez(f,**provisional);f.flush();os.fsync(f.fileno())
        p.save(p.OUT,'unadmitted_output_AD_capture_v1.json',dict(status='UNADMITTED_IMMEDIATE_OUTPUT_AD_CAPTURE',
            array_binding=p.bind(capture_path.relative_to(p.ROOT).as_posix()),CPU_output_AD_calls=1,postchecks_complete=False))
"""
    assert marker in worker;worker=worker.replace(marker,marker+capture)
    late="    with path.open('xb') as f:\n        np.savez(f, **output_arrays); f.flush(); os.fsync(f.fileno())\n"
    assert late in worker;worker=worker.replace(late,"    need(path.is_file(),'Immediate unadmitted original capture exists before late admission')\n")
    executor=(ROOT/p.SOURCE).read_text('utf8').replace('mixed_output_worker_e565_v1','mixed_output_worker_e565_r2_v1')
    executor=executor.replace(p.SOURCE,EXECUTOR).replace("e565_two_case_mixed5_output_cotangent_20261020'","e565_two_case_mixed5_output_cotangent_20261020_r2'")
    executor=executor.replace("e565_mixed5_CPU_preflight_20261020'","e565_mixed5_CPU_preflight_20261020_r2'").replace('E565_NONCE','E565_R2_NONCE')
    preparer=(ROOT/'assets/prepare_e565_two_case_mixed5_cotangent_v1.py').read_text('utf8')
    preparer=preparer.replace('execute_e565_two_case_mixed5_cotangent_v1','execute_e565_two_case_mixed5_cotangent_r2_v1')
    preparer=preparer.replace('prepare_e565_two_case_mixed5_cotangent_v1','prepare_e565_two_case_mixed5_cotangent_r2_v1')
    preparer=preparer.replace('assets/mixed_output_worker_e565_v1.py',WORKER)
    preparer=preparer.replace("sources=[SOURCE,p.SOURCE,", "sources=[SOURCE,p.SOURCE,'"+SOURCE+"',")
    return {WORKER:worker,EXECUTOR:executor,PREPARER:preparer}


def main():
    p.c.framework_free();out=p.read(p.NS+'/actual_outcome_v1.json')
    p.c.require(out['status']=='STOP_CPU_MIXED5_NO_RETRY' and out['CPU_output_AD_calls']==1 and out['resources_closed'],'Preserve original consumed AD and stop')
    plan=p.read(p.NS+'/CPU_plan_v1.json');design=p.read(plan['design_binding']['path'])
    p.c.require('expected_combined_four_JVP_products_exact' in design and 'expected_combined_JVP_products_exact' not in design,'Observed field mismatch, no invented numerical failure')
    texts=sources()
    for path,text in texts.items():
        compile(text,path,'exec')
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    namespace={};exec(compile(SCHEMA,'schema_only','exec'),namespace);namespace['validate_design_schema'](plan,design,p.c.require)
    tree=ast.parse(texts[WORKER]);required={n.slice.value for n in ast.walk(tree) if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name)
        and n.value.id=='design' and isinstance(n.slice,ast.Constant) and isinstance(n.slice.value,str)}
    p.c.require(required<=set(design),'Every actual design lookup resolved before AD, including late combined products')
    main_fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    calls=[n for n in ast.walk(main_fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='grad']
    schema_call=next(n for n in ast.walk(main_fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='validate_design_schema')
    capture=next(n for n in ast.walk(main_fn) if isinstance(n,ast.Constant) and n.value=='UNADMITTED_IMMEDIATE_OUTPUT_AD_CAPTURE')
    late=next(n for n in ast.walk(main_fn) if isinstance(n,ast.Constant) and n.value=='expected_combined_four_JVP_products_exact')
    p.c.require(len(calls)==1 and schema_call.lineno<calls[0].lineno<capture.lineno<late.lineno,'Schema before AD and immediate exclusive capture before later checks')
    p.save(p.OUT,'CPU_only_postcheck_schema_repair_v1.json',dict(status='PASS_METADATA_SCHEMA_REPAIR_ONLY_NO_AD_RETRY',
        original_error='KeyError expected_combined_JVP_products_exact',actual_frozen_field='expected_combined_four_JVP_products_exact',
        corrected_source_bindings=[p.bind(path) for path in texts],all_actual_design_lookups_checked=sorted(required),
        immediate_capture_precedes_late_admission_by_AST=True,scientific_geometry_source_unchanged=True,
        real_revision_numeric_and_lifecycle_preflight_NOT_executed=True,revision_AD_ready=False,revision_execution_consumed=False,
        new_GPU_calls=0,new_AD_calls=0,new_parameter_points=0,automatic_AD_retries=0))
    print(json.dumps(dict(status='PASS_CPU_ONLY_SCHEMA_REPAIR',new_AD_calls=0,actual_revision_runtime_exercised=False)))


if __name__=='__main__':main()
