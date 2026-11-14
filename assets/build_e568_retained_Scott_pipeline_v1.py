"""Derive adapters from admitted E560 sources; preserve the full executed JVP body."""
from pathlib import Path
import ast,re
ROOT=Path(__file__).resolve().parents[1]
ADAPTER='assets/retained_Scott_direction_e568_v1.py'
RUNTIME='assets/retained_Scott_runtime_e568_v1.py'
TARGET='assets/execute_e569_retained_Scott_two_case_v1.py'
SUPPORT='assets/retained_Scott_CPU_support_e568_v1.py'
PREFLIGHT='assets/preflight_e568_retained_Scott_v1.py'


def replace(text,old,new):
    assert text.count(old)==1,(old,text.count(old));return text.replace(old,new,1)


def translate(text):
    for old,new in [('e560_shared_gradient_pipeline_preparation','e568_retained_Scott_pipeline_preparation'),('e561_shared_gradient_two_case_response','e569_retained_Scott_two_case_response'),
        ('shared_gradient_direction_e560','retained_Scott_direction_e568'),('shared_gradient_runtime_e560','retained_Scott_runtime_e568'),('shared_gradient_reference_e560','retained_Scott_reference_e568'),
        ('shared_gradient_CPU_support_e560','retained_Scott_CPU_support_e568'),('execute_e561_shared_gradient_two_case','execute_e569_retained_Scott_two_case'),('preflight_e560_shared_gradient','preflight_e568_retained_Scott'),
        ('E560_','E568_'),('E561_','E569_')]:text=text.replace(old,new)
    return text


def build_adapter(binding):
    text=translate((ROOT/'assets/shared_gradient_direction_e560_v1.py').read_text('utf8'))
    text=re.sub(r'^DESIGN_BINDING=.*$', 'DESIGN_BINDING='+repr(binding),text,count=1,flags=re.M)
    text=replace(text,"reference['source_gradient_bindings']==[r['binding'] for r in contract['source_gradient_rows']]","reference['source_gradient_bindings']==[r['binding'] for r in contract['reference_gradient_rows']]")
    text=replace(text,"direction_receipt['source_gradient_bindings']==reference['source_gradient_bindings']","direction_receipt['source_gradient_bindings']==reference['direction_source_bindings']")
    compile(text,ADAPTER,'exec');return text


def build_runtime():
    text=translate((ROOT/'assets/shared_gradient_runtime_e560_v1.py').read_text('utf8'))
    text=replace(text,"reference['source_gradient_bindings']==[r['binding'] for r in plan['source_gradient_rows']]","reference['source_gradient_bindings']==[r['binding'] for r in plan['reference_gradient_rows']]")
    # Readback has no scientific frameworks; all actual mixed q/primitive pairs are
    # recomputed by a separate owned CPU acceptance below during preparation and
    # by the CPU workers during the named actual pipeline.
    marker="    return save('independent_two_case_current_gradient_readback_v1.json'"
    addition="""    from assets.retained_Scott_reference_e568_v1 import combine_mixed5,independent_mixed5_readback
    binding_check(plan['mixed5_array_binding']);seed_arrays=arrays(plan['mixed5_array_binding']['path']);mixed_design=read(plan['mixed5_design_binding']['path']);proof=read(plan['mixed5_proof_binding']['path']);independent_mixed=[]
    for i,label in enumerate(('Scott','Wayne')):
        gpu=require_phase_closed(label+'_GPU');raw=arrays(gpu['raw_binding']['path']);detail=read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')
        independent_mixed.append(independent_mixed5_readback(raw=raw,seed_arrays=seed_arrays,packet=mixed_design['cases'][i],detail=detail,proof=proof,numeric=plan['mixed5_numeric_rules'],require=c.require,case_index=i))
    save('independent_two_case_mixed5_original_array_readback_v1.json',dict(cases=independent_mixed,no_Torch_or_AD=True))
    mixed=[read(NS+'/'+label+'_CPU/case173_and5985_directional_response_v1.json')['current_mixed5_response'] for label in ('Scott','Wayne')]
    save('two_case_mixed5_information_response_v1.json',combine_mixed5(mixed,c.require))
"""
    assert text.count(marker)==1;text=text.replace(marker,addition+marker,1)
    compile(text,RUNTIME,'exec');return text


def build_worker():
    text=translate((ROOT/'assets/execute_e561_shared_gradient_two_case_v1.py').read_text('utf8'))
    text=replace(text,"    result['status']='COMPLETE_ONE_CASE_CURRENT_GRADIENT_RESPONSE'","""    from assets.retained_Scott_reference_e568_v1 import review_mixed5
    result['current_mixed5_response']=review_mixed5(np=np,captured=captured,q_arrays=arrays(plan['mixed5_array_binding']),
        seed=read(plan['mixed5_seed_binding']['path']),packet=read(plan['mixed5_design_binding']['path'])['cases'][CASE_INDEX[phase]],
        response=result,bank=arrays(spec['scoring_only_inputs_binding']),numeric=plan['mixed5_numeric_rules'],
        proof=read(plan['mixed5_proof_binding']['path']),require=require,budget=budget,case_index=CASE_INDEX[phase])
    result['status']='COMPLETE_ONE_CASE_CURRENT_GRADIENT_RESPONSE'""")
    text=replace(text,"paths=[r['binding']['path'] for r in plan['source_gradient_rows']]","paths=[r['binding']['path'] for r in plan['reference_gradient_rows']]")
    text=replace(text,"rows=plan['source_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer']","rows=plan['reference_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer']")
    start=text.index("    require(abs(reference['rounded_source_sum_squared_norm']")
    end=text.index("    rb=save('actual_full_stable_current_gradient_reference_v1.json'",start)
    text=text[:start]+"""    for i,key in enumerate(('Scott_norm2','Wayne_norm2')):
        require(abs(reference['source_squared_norms'][i]-prior['products'][key])<=reference['source_norm_arithmetic_allowances'][i]+prior['arithmetic_allowances'][key],'Original old case norm reconciled')
    require(abs(reference['source_cross']-prior['products']['cross'])<=reference['source_cross_arithmetic_allowance']+prior['arithmetic_allowances']['cross'],'Original cross reconciled')
"""+text[end:]
    compile(text,TARGET,'exec');return text


def build_support():
    text=translate((ROOT/'assets/shared_gradient_CPU_support_e560_v1.py').read_text('utf8'));compile(text,SUPPORT,'exec');return text


def build_preflight():
    text=translate((ROOT/'assets/preflight_e560_shared_gradient_v1.py').read_text('utf8'))
    text=replace(text,"rows=plan['source_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer']","rows=plan['reference_gradient_rows'],layout=plan['named_layout'],normalizer=plan['normalizer']")
    text=replace(text,"[r['binding']['path'] for r in plan['source_gradient_rows']]","[r['binding']['path'] for r in plan['reference_gradient_rows']]")
    marker="    old=arrays(cp['old_anchor_capture_binding']);rejected=[]"
    addition="""    from assets.retained_Scott_reference_e568_v1 import review_mixed5,combine_mixed5,independent_mixed5_readback
    mixed_arrays=arrays(plan['mixed5_array_binding']);mixed=[]
    for i in range(2):
        mixed.append(review_mixed5(np=np,captured=captures[i],q_arrays=mixed_arrays,seed=read(plan['mixed5_seed_binding']['path']),
            packet=read(plan['mixed5_design_binding']['path'])['cases'][i],response=responses[i],bank=arrays(plan['case_specs'][i]['scoring_only_inputs_binding']),
            numeric=plan['mixed5_numeric_rules'],proof=read(plan['mixed5_proof_binding']['path']),require=c.require,budget=budget,case_index=i))
    from assets.finalize_e400_composite_output_v1 import arrays as raw_arrays
    original_seed_arrays=raw_arrays(plan['mixed5_array_binding']['path']);independent=[]
    for i in range(2):
        detail=dict(responses[i],current_mixed5_response=mixed[i])
        independent.append(independent_mixed5_readback(raw=raw_arrays(cp['historical_cases'][i]['capture_binding']['path']),seed_arrays=original_seed_arrays,
            packet=read(plan['mixed5_design_binding']['path'])['cases'][i],detail=detail,proof=read(plan['mixed5_proof_binding']['path']),numeric=plan['mixed5_numeric_rules'],require=c.require,case_index=i))
    save('actual_historical_mixed5_response_replay_v1.json',dict(cases=mixed,combined=combine_mixed5(mixed,c.require),independent_raw_readback=independent,historical_direction_index=1,
        prospective_retained_direction_admitted=False,new_GPU_calls=0,new_AD_calls=0))
"""
    text=replace(text,marker,addition+marker)
    # Actual GPU opens only Scott, not paired Wayne.
    compile(text,PREFLIGHT,'exec');return text
