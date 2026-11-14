"""CPU-only prepare and accept one actual-reference/two-case future JVP run."""
from pathlib import Path
import ast,copy,importlib,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.build_e568_retained_Scott_pipeline_v1 import ADAPTER,RUNTIME,TARGET,SUPPORT,build_adapter,build_runtime,build_worker,build_support,build_preflight
from assets.gpu_read_manifest_e532_v1 import partition
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS='logs/e568_retained_Scott_pipeline_preparation_20261020';OUT=ROOT/NS
PREV='logs/e567_retained_Scott_minimum_response_design_20261020';RUN='logs/e561_shared_gradient_two_case_response_20261020'
SOURCE='assets/prepare_e568_retained_Scott_pipeline_v1.py'
read=lambda p:json.loads((ROOT/p).read_bytes())
bind=lambda p:c.snapshot(p)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,separators=(',',':'),allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def main():
    c.framework_free();c.require(not OUT.exists() and not (ROOT/'logs/e569_retained_Scott_two_case_response_20261020').exists(),'Fresh CPU preparation, future actual pair unconsumed')
    scope=read(PREV+'/next_CPU_retained_Scott_pipeline_preparation_scope_v1.json')
    for b in scope['input_bindings']:c.require(bind(b['path'])==b,'Frozen current CPU preparation scope')
    design=read(scope['input_bindings'][0]['path']);formula=read(scope['input_bindings'][1]['path']);base=read(RUN+'/execution_plan_v1.json')
    gpu=read(RUN+'/Wayne_GPU/GPU_worker_result_v1.json');catalog=read(base['direction_catalog_binding']['path'])
    c.require(formula['source_map_row']==scope['source_map_row'] and formula['reference_only_Wayne_map_row']==scope['reference_only_Wayne_map_row'] and formula['fixed_point_state_hash']==base['expected_point_state_hashes']['fixed_E521'],'Exact accepted current gradient and fixed point')
    OUT.mkdir()
    contract=dict(status='FROZEN_CURRENT_GRADIENT_JVP_ADAPTER_NO_CURRENT_EXECUTION',prospective_sign=-1,maximum_new_parameter_points=0,
        source_gradient_rows=[formula['source_map_row']],reference_gradient_rows=[formula['source_map_row'],formula['reference_only_Wayne_map_row']],normalizer=formula['positive_frozen_Float64_normalizer'],named_layout=catalog['named_layout'],
        catalog_binding=base['direction_catalog_binding'],original_execution_plan_binding=bind(RUN+'/execution_plan_v1.json'),
        fixed_parameter_construction_binding=gpu['construction_binding'],fixed_point_state_hash=formula['fixed_point_state_hash'],
        case_specs=base['case_specs'],design_binding=scope['input_bindings'][0])
    cb=save('current_gradient_JVP_adapter_contract_v1.json',contract)
    texts={ADAPTER:build_adapter(cb),RUNTIME:build_runtime(),TARGET:build_worker(),SUPPORT:build_support(),'assets/preflight_e568_retained_Scott_v1.py':build_preflight()}
    for path,text in texts.items():
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    env=read(base['worker_environment_contract_binding']['path']);eb=save('worker_environment_contract_v1.json',env)
    paths=[SOURCE,'assets/build_e568_retained_Scott_pipeline_v1.py','assets/preflight_e568_retained_Scott_v1.py',
        'assets/retained_Scott_reference_e568_v1.py',ADAPTER,RUNTIME,TARGET,SUPPORT,
        'assets/derive_e568_preparation_v1.py','assets/build_e550_current_gradient_pipeline_v1.py','assets/shared_gradient_reference_e560_v1.py','assets/current_gradient_reference_e550_v1.py','assets/mixed_output_geometry_e565_v1.py',
        'assets/stable_parameter_dot_e406_r2_v1.py','assets/native3_binary_boundary_e546_r2_v1.py',
        'assets/saved_direction_protection_e383_v2.py','assets/current_point_response_e474_v1.py']
    plan=copy.deepcopy(base)
    plan.update(status='PREPARED_REFERENCE_FIRST_TWO_CASE_CURRENT_NEGATIVE_GRADIENT_JVPS',owner_seconds=3600,
        source_gradient_rows=[formula['source_map_row']],reference_gradient_rows=[formula['source_map_row'],formula['reference_only_Wayne_map_row']],normalizer=contract['normalizer'],named_layout=contract['named_layout'],
        native4_numerical_rules=dict(self_adjoint_abs=design['numerical_contract']['original_slope_abs'],self_adjoint_rel=design['numerical_contract']['original_slope_rel']),
        native4_design_binding=read(base['native4_seed_binding']['path'])['design_binding'],
        prior_shared_review_binding=bind('logs/e557_two_case_native4_parameter_vjp_20261020/SHARED_CPU/stable_five_map_shared_review_v1.json'),
        worker_environment_contract_binding=eb,current_gradient_contract_binding=cb,
        GPU_worker_seconds=780,GPU_watchdog_seconds=810,CPU_review_seconds=120,
        phase_worker_seconds=design['prospective_pipeline']['worker_seconds'],phase_watchdog_seconds=design['prospective_pipeline']['watchdog_seconds'],
        reference_worker_seconds=420,independent_readback_reserve_seconds=150,final_cleanup_reserve_seconds=150,
        maximum_parameter_JVPs=2,maximum_parameter_VJPs=0,new_AD_calls=2,maximum_new_parameter_points=0,new_unique_parameter_definitions=0,
        maximum_new_unique_gradient_directions=1,new_parameter_directions=1,current_direction_role='current_shared_native4_negative_rounded_sum_gradient',
        parameter_map_export_bytes=0,output_bytes=64<<20,field_cap=800,expected_fields_per_network=800,
        expected_actual_field_counts=dict.fromkeys(('joint','audio','expression','gesture'),800),temporary_state_reconstructions=2,
        remaining_phases_reservation='All remaining workers +150s independent readback +150s original cleanup',
        actual_GPU_runtime_exercised=False,actual_direction_full_reference_exercised=False,training_authorized=False,automatic_retries=0)
    mixed_seed_path='logs/e565_two_case_mixed5_output_cotangent_20261020_r2/admitted_two_case_mixed5_output_seeds_v1.json'
    mixed_seed=read(mixed_seed_path)
    plan.update(mixed5_seed_binding=bind(mixed_seed_path),mixed5_array_binding=mixed_seed['array_binding'],mixed5_design_binding=mixed_seed['design_binding'],
        mixed5_proof_binding=design['original_exact_four_column_proof_binding'],mixed5_numeric_rules=design['numerical_contract']['mixed_output_numeric_rules'],
        current_direction_role='current_retained_Scott_native4_negative_gradient')
    plan.pop('current_direction_index',None)
    # Preserve all original CPU integrity records while denying q and historical
    # JVPs inside GPU processes, before every scientific binding check.
    cpu_only=set(design['GPU_input_policy']['CPU_only_or_GPU_denied_paths'])
    cpu_only.update(b['path'] for b in base['worker_bindings'] if b['path'].startswith('logs/e555_two_case_native4_output_cotangent_20261020/'))
    cpu_only.update(r['binding']['path'] for r in base['small_inputs'] if r['binding']['path'].startswith('logs/e555_two_case_native4_output_cotangent_20261020/'))
    cpu_only.update([plan['mixed5_seed_binding']['path'],plan['mixed5_array_binding']['path'],plan['mixed5_design_binding']['path']])
    plan['GPU_forbidden_scoring_and_old_outputs']=sorted(cpu_only)
    plan['GPU_input_bindings']=[b for b in base['GPU_input_bindings'] if b['path'] not in cpu_only]
    plan['blocked_parameter_paths']=sorted(set(base['blocked_parameter_paths'])|{formula['source_map_row']['binding']['path'],formula['reference_only_Wayne_map_row']['binding']['path']})
    plan['sources']=[r for r in base['sources'] if r['binding']['path'] not in cpu_only]+[c.snapshot(p) for p in paths]
    plan['protected']=[r for r in base['protected'] if r['binding']['path'] not in cpu_only]
    plan['small_inputs']=base['small_inputs']+[c.snapshot(b['path']) for b in scope['input_bindings']]+[c.snapshot(cb['path'])]
    plan['worker_bindings']=list({b['path']:b for b in base['worker_bindings']+scope['input_bindings']+[cb,eb]+[bind(p) for p in paths]}.values())
    plan['worker_bindings'] += [plan['mixed5_seed_binding'],plan['mixed5_array_binding'],plan['mixed5_design_binding'],plan['mixed5_proof_binding'],plan['native4_array_binding']]
    split=partition(plan);plan['parent_integrity_bindings']=list({b['path']:b for b in split['CPU_parent_before_after_integrity_bindings']+[r['binding'] for r in base['sources']+base['protected']]}.values())
    protocol=read(plan['original_runtime_protocol_binding']['path'])
    inputs=[b['path'] for b in plan['GPU_input_bindings']+split['GPU_startup_binding_checks']]
    inputs += [r['binding']['path'] for r in plan['sources']+plan['protected']+split['GPU_post_small_input_checks']]
    inputs += [s['fixed_primal_reference_binding']['path'] for s in plan['case_specs']]
    inputs += [r['binding']['path'] for r in protocol['materials'] if r['role'] in ('checkpoint','raw_B1')]
    inputs += [catalog['common_materials']['anchor_delta']['binding']['path']]+[d['raw_gradient']['binding']['path'] for d in catalog['directions']]+[formula['source_map_row']['binding']['path']]
    plan['allowed_GPU_binary_inputs']=sorted({p for p in inputs if Path(p).suffix.lower() in ('.npz','.bin','.npy','.tar','.pt','.pth')}-cpu_only)
    pb=save('prepared_reference_first_two_case_plan_v1.json',plan)
    replays=[];arrays=[];bindings=scope['input_bindings']+[cb,eb]+[bind(p) for p in paths]
    for phase,spec in zip(('Scott','Wayne'),base['case_specs']):
        oldgpu=read('logs/e538_strict_common_anchor_direction01_20261020/'+phase+'_GPU/GPU_worker_result_v1.json')
        oldcpu=read('logs/e538_strict_common_anchor_direction01_20261020/'+phase+'_CPU/CPU_review_v1.json')
        replays.append(dict(capture_binding=oldgpu['raw_binding'],response_binding=oldcpu['details_binding']))
        arrays += [oldgpu['raw_binding'],spec['scoring_only_inputs_binding'],spec['fixed_primal_reference_binding']]
        bindings += [oldcpu['details_binding'],spec['native_expression_context_binding']]
    oldcapture=catalog['directions'][1]['JVP_capture_binding'];arrays += [oldcapture,plan['native4_array_binding'],plan['mixed5_array_binding']]
    cp=save('CPU_preparation_plan_v1.json',dict(prepared_plan_binding=pb,bindings=bindings,array_bindings=arrays,historical_cases=replays,
        old_anchor_capture_binding=oldcapture,historical_parameter_pairing_binding=plan['prior_shared_review_binding']))
    # Before any child, check all global dependencies and exact unchanged math.
    check_sources(cb,texts)
    from assets import retained_Scott_CPU_support_e568_v1 as support
    support.owned(cp,'--cpu-worker');support.owned(cp,'--boundary-worker');support.test_guard('STOP');support.test_guard('DEADLINE')
    finish(scope,plan,pb,cb,cp,texts)


def check_sources(cb,texts):
    import builtins,symtable
    for path,text in texts.items():c.require((ROOT/path).read_text('utf8')==text,'Reproducible derived source')
    for path in (ADAPTER,RUNTIME,TARGET,SUPPORT,'assets/retained_Scott_reference_e568_v1.py','assets/preflight_e568_retained_Scott_v1.py',SOURCE):
        module=importlib.import_module(path[:-3].replace('/','.'));table=symtable.symtable((ROOT/path).read_text('utf8'),path,'exec');missing=[]
        def visit(t):
            for s in t.get_symbols():
                if s.is_global() and s.is_referenced() and s.get_name() not in module.__dict__ and not hasattr(builtins,s.get_name()):missing.append(s.get_name())
            for child in t.get_children():visit(child)
        visit(table);c.require(not missing,'All real helper globals resolved '+path+':'+str(missing))
    from assets.build_e550_current_gradient_pipeline_v1 import function
    old=function('assets/shared_gradient_direction_e560_v1.py','run_same_point_direction');new=function(ADAPTER,'run_same_point_direction')
    def body(source):
        text=source[source.index('    import numpy as np'):].replace('new_gradient_directions=1','new_gradient_directions=0')
        return ast.dump(ast.parse('def same():\n'+text),include_attributes=False)
    c.require(body(old)==body(new),'Entire executed RK4/history/forwardAD/noise/time/state restoration body unchanged')
    from assets import retained_Scott_runtime_e568_v1 as runtime
    c.require(runtime.ORDER==['REFERENCE_CPU','Scott_GPU','Scott_CPU','Wayne_GPU','Wayne_CPU']
        and runtime.WATCH['REFERENCE_CPU']==450 and runtime.WORK['REFERENCE_CPU']==420
        and sum(runtime.WATCH.values())+300==2670 and sum(runtime.WORK.values())+300==2520,'Reference first and all actual phase budgets fit3600')
    c.framework_free()


def finish(scope,plan,pb,cb,cp,texts):
    from assets import retained_Scott_runtime_e568_v1 as runtime
    replay=read(NS+'/actual_two_case_analytic_replay_and_historical_native4_v1.json');boundary=read(NS+'/actual_GPU_startup_postcheck_and_denied_set_v1.json')
    prefix=read(NS+'/actual_current_gradient_prefix_arithmetic_v1.json')
    c.require(len(replay['cases'])==2 and all(r['native_signed_responses']==346 and r['physical_primitive_responses']==5985 for r in replay['cases'])
        and all(r['rejected'] for r in replay['old_anchor_rejections']) and replay['self_reference_is_existing_direction1_not_new_negative_gradient'],'Real two-case replay and old-anchor rejections, not prospective admission')
    c.require(boundary['all_declared_CPU_only_paths_denied'] and {r['path'] for r in boundary['denied_opens']}==set(plan['GPU_forbidden_scoring_and_old_outputs']),'Every exact declared CPU-only denial passed')
    c.require(prefix['coordinates']==262144 and prefix['prefix_only'] and not prefix['full_raw_SHA_and_named_verified'],'Only bounded original coordinates tested')
    outcomes=[];exits=[]
    for phase in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        path=NS+'/'+phase+'_owned_outcome_v1.json';row=read(path)
        c.require(not row['errors'] and row['resources_closed'] and runtime.closed(row['owned_cleanup']),'All actual CPU native resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])));outcomes.append(bind(path))
    check_sources(cb,texts)
    for b in plan['parent_integrity_bindings']:c.require(bind(b['path'])==b,'All original small scientific integrity inputs preserved')
    c.require(all(c.identity(c.plain(ROOT/r['binding']['path']))==r['identity'] for r in plan['source_gradient_rows']) and not runtime.OUT.exists(),'Current raw map identity stable; future actual pair unconsumed')
    mixed=read(NS+'/actual_historical_mixed5_response_replay_v1.json')
    c.require(len(mixed['cases'])==2 and [len(r['primitive_rows']) for r in mixed['cases']]==[2,3]
        and not mixed['prospective_retained_direction_admitted'],'Actual old-direction mixed5 checks only, no prospective response admission')
    ready=save('independent_preflight_v1.json',dict(status='PASS_E568_REFERENCE_FIRST_CURRENT_GRADIENT_TWO_CASE_PREPARATION',
        ready_for_one_reference_first_two_case_run=True,prepared_plan_binding=pb,contract_binding=cb,
        real_analytic_replay_binding=bind(NS+'/actual_two_case_analytic_replay_and_historical_native4_v1.json'),
        actual_bounded_prefix_binding=bind(NS+'/actual_current_gradient_prefix_arithmetic_v1.json'),
        production_read_boundary_binding=bind(NS+'/actual_GPU_startup_postcheck_and_denied_set_v1.json'),
        owned_outcome_bindings=outcomes,original_process_exit_facts=exits,actual3600_shared_STOP_and_deadline_passed=True,
        full_current_direction_or_reference_not_materialized=True,actual_new_JVP_runtime_exercised=False,
        original_forwardAD_RK4_history_math_unchanged=True,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0))
    save('next_reference_first_two_case_GPU_scope_v1.json',dict(status='READY_ONE_REFERENCE_FIRST_CURRENT_GRADIENT_TWO_CASE_ATTEMPT',
        prepared_plan_binding=pb,preflight_binding=ready,input_bindings=[pb,ready]+plan['worker_bindings'],
        scope='A later continuation may run only the named E569 pipeline: first owned full stable current-g/reference and actual rounded named digest; then same E521/same Scott-only negative-divide vector Scott GPU/CPU and Wayne GPU/CPU; then independent full readback/cleanup. Preserve all13 primals/9 tangents/full20-frame generated history, both original full contracts, both own saved-q/native2/case adjoints and combined native4 adjoint, source/B1/RNG/options/object/version restoration and exact input boundary. One unique new mathematical direction, two actual JVPs, no new parameter VJP, point, correction coefficients, solve, training, other case, automatic retry or later batch.',
        owner_seconds=3600,maximum_real_network_JVPs=2,maximum_unique_new_parameter_directions=1,new_parameter_points=0,new_parameter_VJPs=0,
        new_coefficients=0,optimizer_updates=0,automatic_retries=0,minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,
        minimum_free_disk_bytes=16<<30,resource_preflight_does_not_consume_case=True))
    save('CPU_preparation_completion_v1.json',dict(status='COMPLETE_E568_CURRENT_GRADIENT_PIPELINE_CPU_PREPARATION',
        prepared_plan_binding=pb,independent_preflight_binding=ready,CPU_preparation_plan_binding=cp,
        original_process_exit_facts=exits,new_GPU_calls=0,new_AD_calls=0,new_parameter_directions=0,new_parameter_points=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_E568_CPU_PREPARATION',ready_for_one_later_two_case_attempt=True,new_GPU_calls=0,new_AD_calls=0,resources_closed=True)))


if __name__=='__main__':main()
