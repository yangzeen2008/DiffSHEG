"""Generate CPU preparation and historical acceptance from the admitted E550 workflow."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def replace(text,a,b):
    assert a in text,a
    return text.replace(a,b)


def preparation():
    s=(ROOT/'assets/prepare_e550_current_gradient_pipeline_v1.py').read_text('utf8')
    for a,b in (
        ('build_e550_current_gradient_pipeline','build_e560_shared_gradient_pipeline'),
        ('e550_current_gradient_pipeline_preparation','e560_shared_gradient_pipeline_preparation'),
        ('e551_current_gradient_two_case_response','e561_shared_gradient_two_case_response'),
        ('e549_current_gradient_response_design','e559_shared_gradient_response_design'),
        ('e547_current_native3_parameter_vjp','e557_two_case_native4_parameter_vjp'),
        ('prepare_e550_current_gradient_pipeline','prepare_e560_shared_gradient_pipeline'),
        ('preflight_e550_current_gradient','preflight_e560_shared_gradient'),
        ('current_gradient_reference_e550','shared_gradient_reference_e560'),
        ('current_gradient_runtime_e550','shared_gradient_runtime_e560'),
        ('current_gradient_CPU_support_e550','shared_gradient_CPU_support_e560'),
        ('next_CPU_current_gradient_JVP_preparation_scope','next_CPU_shared_gradient_JVP_pipeline_preparation_scope'),
        ('native3','native4'),('E550','E560'),('E551','E561'),('2700','3600')):s=s.replace(a,b)
    s=replace(s,"formula=design['parameter_formula'];base=read(RUN+'/execution_plan_v1.json')","formula=read(scope['input_bindings'][1]['path']);base=read(RUN+'/execution_plan_v1.json')")
    s=replace(s,"formula['source_current_gradient_row']==gpu['map_row']","formula['ordered_source_rows']==scope['source_map_rows']")
    s=replace(s,"source_gradient_row=gpu['map_row']","source_gradient_rows=formula['ordered_source_rows']")
    s=s.replace("formula['positive_frozen_binary64_normalizer']","formula['positive_frozen_Float64_normalizer']")
    s=replace(s,"native4_numerical_rules=design['required_checks']['numerical'],native4_scalar_packet_binding=read(base['native4_seed_binding']['path'])['scalar_packet_binding'],","native4_numerical_rules=dict(self_adjoint_abs=design['numerical_contract']['original_slope_abs'],self_adjoint_rel=design['numerical_contract']['original_slope_rel']),\n        native4_design_binding=read(base['native4_seed_binding']['path'])['design_binding'],\n        prior_shared_review_binding=bind(RUN+'/SHARED_CPU/stable_five_map_shared_review_v1.json'),")
    s=s.replace('reference_worker_seconds=180','reference_worker_seconds=420').replace('final_cleanup_reserve_seconds=120','final_cleanup_reserve_seconds=150')
    s=s.replace('prospective_current_native4_negative_gradient','current_shared_native4_negative_rounded_sum_gradient').replace('+120s original cleanup','+150s original cleanup')
    s=replace(s,"design['GPU_input_policy']['additionally_CPU_only_or_GPU_denied_paths']","design['GPU_input_policy']['CPU_only_or_GPU_denied_paths']")
    s=s.replace('logs/e545_current_Wayne_native4_output_cotangent_20261020/','logs/e555_two_case_native4_output_cotangent_20261020/')
    s=replace(s,"|{gpu['map_row']['binding']['path']}","|{r['binding']['path'] for r in formula['ordered_source_rows']}")
    s=replace(s,"+[gpu['map_row']['binding']['path']]","+[r['binding']['path'] for r in formula['ordered_source_rows']]")
    s=replace(s,"historical_parameter_pairing_binding=bind(RUN+'/Wayne_CPU/stable_three_map_review_v1.json')","historical_parameter_pairing_binding=plan['prior_shared_review_binding']")
    s=replace(s,"and sum(runtime.WATCH.values())+270==2400 and sum(runtime.WORK.values())+270==2250","and runtime.WATCH['REFERENCE_CPU']==450 and runtime.WORK['REFERENCE_CPU']==420\n        and sum(runtime.WATCH.values())+300==2670 and sum(runtime.WORK.values())+300==2520")
    s=replace(s,"c.identity(c.plain(ROOT/plan['source_gradient_row']['binding']['path']))==plan['source_gradient_row']['identity']","all(c.identity(c.plain(ROOT[r['binding']['path']]))==r['identity'] for r in plan['source_gradient_rows'])")
    s=replace(s,"'assets/stable_parameter_dot_e406_r2_v1.py','assets/native4_binary_boundary_e546_r2_v1.py'","'assets/derive_e560_preparation_sources_v1.py','assets/build_e550_current_gradient_pipeline_v1.py',\n        'assets/stable_parameter_dot_e406_r2_v1.py','assets/native3_binary_boundary_e546_r2_v1.py'") if "'assets/native4_binary_boundary" in s else s
    # Actual boundary module keeps its historical filename.
    s=s.replace('assets.native4_binary_boundary_e546_r2_v1','assets.native3_binary_boundary_e546_r2_v1')
    s=s.replace("env=read('logs/e546_current_native4_parameter_pipeline_20261020_r4/worker_environment_contract_v1.json')","env=read(base['worker_environment_contract_binding']['path'])")
    s=s.replace('Wayne saved-q/native4/self adjoints','both own saved-q/native2/case adjoints and combined native4 adjoint')
    s=s.replace('new mathematical current-g/reference','new mathematical shared-g/reference')
    s=s.replace("ROOT[r['binding']['path']]","ROOT/r['binding']['path']")
    s=s.replace('same rounded negative-g vector','same ordered-add/negative-divide shared vector')
    s=s.replace("    plan['sources']=base['sources']+[c.snapshot(p) for p in paths]","    plan['sources']=[r for r in base['sources'] if r['binding']['path'] not in cpu_only]+[c.snapshot(p) for p in paths]\n    plan['protected']=[r for r in base['protected'] if r['binding']['path'] not in cpu_only]")
    # Parent retains all records, including any CPU-only metadata removed from GPU snapshots.
    s=replace(s,"plan['parent_integrity_bindings']=split['CPU_parent_before_after_integrity_bindings']","plan['parent_integrity_bindings']=list({b['path']:b for b in split['CPU_parent_before_after_integrity_bindings']+[r['binding'] for r in base['sources']+base['protected']]}.values())")
    s=replace(s,"for b in plan['parent_integrity_bindings']:c.require(bind(b['path'])==b,'All original small scientific integrity inputs preserved')","for b in plan['parent_integrity_bindings']:c.require(bind(b['path'])==b,'All original small scientific integrity inputs preserved')") if "for b in plan['parent_integrity_bindings']:c.require(bind(b['path'])==b,'All original small scientific" in s else s
    return s


def preflight():
    s=(ROOT/'assets/preflight_e550_current_gradient_v1.py').read_text('utf8')
    for a,b in (
        ('e550_current_gradient_pipeline_preparation','e560_shared_gradient_pipeline_preparation'),
        ('E550_NONCE','E560_NONCE'),('current_gradient_reference_e550','shared_gradient_reference_e560'),
        ('current_gradient_direction_e550','shared_gradient_direction_e560'),('review_native3','review_native4'),('native3_array_binding','native4_array_binding'),
        ('native3_seed_binding','native4_seed_binding'),('native3_numerical_rules','native4_numerical_rules'),('historical_native3','historical_native4')):s=s.replace(a,b)
    s=replace(s,"+[plan['source_gradient_row']['binding']['path']]","+[r['binding']['path'] for r in plan['source_gradient_rows']]")
    s=replace(s,"row=plan['source_gradient_row']","rows=plan['source_gradient_rows']")
    s=replace(s,'historical=[];last=None;last_response=None','historical=[];captures=[];responses=[]')
    s=replace(s,'last=captured;last_response=response','captures.append(captured);responses.append(response)')
    start=s.index('    # Exercise the actual new native3/self-adjoint checker')
    end=s.index("    old=arrays(cp['old_anchor_capture_binding'])",start)
    s=s[:start]+'''    # Exercise both new case checkers against actual old direction1, never a prospective target.
    prior=read(cp['historical_parameter_pairing_binding']['path'])
    keys=['Scott_d1','Wayne_d1']
    historical_reference=dict(case_adjoints=[prior['products'][k] for k in keys],
        case_arithmetic_allowances=[prior['arithmetic_allowances'][k] for k in keys])
    seed=read(plan['native4_seed_binding']['path']);packets=read(plan['native4_design_binding']['path'])['cases']
    q_arrays=arrays(plan['native4_array_binding']);extra=[]
    for i in range(2):
        extra.append(review_native4(np=np,captured=captures[i],q_arrays=q_arrays,seed=seed,packet=packets[i],
            response=responses[i],reference=historical_reference,numeric=plan['native4_numerical_rules'],require=c.require,case_index=i))
''' +s[end:]
    s=replace(s,"+[plan['source_gradient_row']]","+plan['source_gradient_rows']")
    return s


if __name__=='__main__':
    for path,text in (('assets/prepare_e560_shared_gradient_pipeline_v1.py',preparation()),('assets/preflight_e560_shared_gradient_v1.py',preflight())):
        compile(text,path,'exec')
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
