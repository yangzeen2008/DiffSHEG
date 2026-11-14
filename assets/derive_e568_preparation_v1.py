"""Reproduce the bounded CPU preparation entry from the admitted E560 entry."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
SOURCE='assets/prepare_e568_retained_Scott_pipeline_v1.py'


def derive():
    from assets.build_e568_retained_Scott_pipeline_v1 import translate,replace
    text=translate((ROOT/'assets/prepare_e560_shared_gradient_pipeline_v1.py').read_text('utf8'))
    for old,new in [('prepare_e560_shared_gradient_pipeline','prepare_e568_retained_Scott_pipeline'),('build_e560_shared_gradient_pipeline','build_e568_retained_Scott_pipeline'),
        ('derive_e560_preparation_sources','derive_e568_preparation'),('finalize_e560_shared_gradient_pipeline','finalize_e568_retained_Scott_pipeline'),
        ('e559_shared_gradient_response_design','e567_retained_Scott_minimum_response_design')]:text=text.replace(old,new)
    text=replace(text,"RUN='logs/e557_two_case_native4_parameter_vjp_20261020'","RUN='logs/e561_shared_gradient_two_case_response_20261020'")
    text=replace(text,'build_worker,build_support,function','build_worker,build_support,build_preflight')
    text=text.replace("next_CPU_shared_gradient_JVP_pipeline_preparation_scope_v1.json","next_CPU_retained_Scott_pipeline_preparation_scope_v1.json")
    text=replace(text,"formula['ordered_source_rows']==scope['source_map_rows']","formula['source_map_row']==scope['source_map_row'] and formula['reference_only_Wayne_map_row']==scope['reference_only_Wayne_map_row']")
    text=text.replace("source_gradient_rows=formula['ordered_source_rows']","source_gradient_rows=[formula['source_map_row']],reference_gradient_rows=[formula['source_map_row'],formula['reference_only_Wayne_map_row']]")
    text=text.replace("[r['binding']['path'] for r in formula['ordered_source_rows']]","[formula['source_map_row']['binding']['path']]")
    text=text.replace("{r['binding']['path'] for r in formula['ordered_source_rows']}","{formula['source_map_row']['binding']['path'],formula['reference_only_Wayne_map_row']['binding']['path']}")
    text=replace(text,"'assets/derive_e568_preparation_v1.py','assets/build_e550_current_gradient_pipeline_v1.py'","'assets/derive_e568_preparation_v1.py','assets/build_e550_current_gradient_pipeline_v1.py','assets/shared_gradient_reference_e560_v1.py','assets/current_gradient_reference_e550_v1.py','assets/mixed_output_geometry_e565_v1.py'")
    text=replace(text,"SUPPORT:build_support()}","SUPPORT:build_support(),'assets/preflight_e568_retained_Scott_v1.py':build_preflight()}")
    # Mixed seed metadata, arrays and exact proof remain CPU only.
    marker="    plan.pop('current_direction_index',None)"
    insertion="""    mixed_seed_path='logs/e565_two_case_mixed5_output_cotangent_20261020_r2/admitted_two_case_mixed5_output_seeds_v1.json'
    mixed_seed=read(mixed_seed_path)
    plan.update(mixed5_seed_binding=bind(mixed_seed_path),mixed5_array_binding=mixed_seed['array_binding'],mixed5_design_binding=mixed_seed['design_binding'],
        mixed5_proof_binding=design['original_exact_four_column_proof_binding'],mixed5_numeric_rules=design['numerical_contract']['mixed_output_numeric_rules'],
        current_direction_role='current_retained_Scott_native4_negative_gradient')
"""
    text=replace(text,marker,insertion+marker)
    text=text.replace("prior_shared_review_binding=bind(RUN+'/SHARED_CPU/stable_five_map_shared_review_v1.json')","prior_shared_review_binding=bind('logs/e557_two_case_native4_parameter_vjp_20261020/SHARED_CPU/stable_five_map_shared_review_v1.json')")
    marker="    plan['GPU_forbidden_scoring_and_old_outputs']=sorted(cpu_only)"
    text=replace(text,marker,"    cpu_only.update([plan['mixed5_seed_binding']['path'],plan['mixed5_array_binding']['path'],plan['mixed5_design_binding']['path']])\n"+marker)
    marker="    split=partition(plan);"
    assert text.count(marker)==1
    text=text.replace(marker,"    plan['worker_bindings'] += [plan['mixed5_seed_binding'],plan['mixed5_array_binding'],plan['mixed5_design_binding'],plan['mixed5_proof_binding'],plan['native4_array_binding']]\n"+marker,1)
    text=replace(text,"arrays += [oldcapture,plan['native4_array_binding']]","arrays += [oldcapture,plan['native4_array_binding'],plan['mixed5_array_binding']]")
    # Source validation now compares to the actually executed E560 adapter body.
    start=text.index("    old=function(");end=text.index("    def body(source):",start)
    text=text[:start]+"    from assets.build_e550_current_gradient_pipeline_v1 import function\n    old=function('assets/shared_gradient_direction_e560_v1.py','run_same_point_direction');new=function(ADAPTER,'run_same_point_direction')\n"+text[end:]
    text=text.replace("E560_REFERENCE_FIRST_CURRENT_GRADIENT_TWO_CASE_PREPARATION","E568_RETAINED_SCOTT_REFERENCE_FIRST_TWO_CASE_PREPARATION")
    text=text.replace("E560_CURRENT_GRADIENT_PIPELINE_CPU_PREPARATION","E568_RETAINED_SCOTT_PIPELINE_CPU_PREPARATION").replace("PASS_E560_CPU_PREPARATION","PASS_E568_CPU_PREPARATION")
    # Explicit prospective name/semantics; no execution as part of preparation.
    text=text.replace('named E561 pipeline','named E569 pipeline').replace('same ordered-add/negative-divide shared vector','same Scott-only negative-divide vector')
    marker="    ready=save('independent_preflight_v1.json'"
    addition="""    mixed=read(NS+'/actual_historical_mixed5_response_replay_v1.json')
    c.require(len(mixed['cases'])==2 and [len(r['primitive_rows']) for r in mixed['cases']]==[2,3]
        and not mixed['prospective_retained_direction_admitted'],'Actual old-direction mixed5 checks only, no prospective response admission')
"""
    assert text.count(marker)==1;text=text.replace(marker,addition+marker,1)
    # Exercise pure archive-based independent mixed readback on actual historical arrays, too.
    text=text.replace("build_adapter,build_runtime,build_worker,build_support,build_preflight","build_adapter,build_runtime,build_worker,build_support,build_preflight")
    compile(text,SOURCE,'exec');return text


if __name__=='__main__':
    text=derive();path=ROOT/SOURCE
    if path.exists():
        assert path.stat().st_size==0,'Never overwrite an existing generated source'
        with path.open('w',encoding='utf8',newline='\n') as f:f.write(text)
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:f.write(text)
