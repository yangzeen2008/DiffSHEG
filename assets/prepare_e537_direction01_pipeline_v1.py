"""Prepare one strict direction1 pair; actual CPU replay and lifecycle checks."""
from pathlib import Path
import ast,copy,json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import probe_e250_cold_sampling_cost_v2 as c
from assets.build_e537_direction01_pipeline_v1 import build,build_support,ADAPTER,RUNTIME,TARGET,SUPPORT
from assets.gpu_read_manifest_e532_v1 import partition
from assets.audit_e273_single_real_field_precision_v1 import not_live
NS='logs/e537_direction01_pipeline_preparation_20261020';OUT=ROOT/NS
SOURCE='assets/prepare_e537_direction01_pipeline_v1.py'
PREV='logs/e536_common_anchor_information_design_20261020'
BASE='logs/e534_strict_common_anchor_direction00_20261020'
read=lambda path:json.loads((ROOT/path).read_bytes())
bind=lambda path:c.snapshot(path)['binding']


def save(name,value):
    with (OUT/name).open('x',encoding='utf8',newline='\n') as f:
        json.dump(value,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
    return bind(NS+'/'+name)


def main():
    c.framework_free();resume=sys.argv[1:]==['--resume-design-only']
    c.require(not (ROOT/'logs/e538_strict_common_anchor_direction01_20261020').exists(),'Unconsumed GPU pair')
    if resume:
        c.require(OUT.exists() and {p.name for p in OUT.iterdir()}=={'two_case_same_E521_direction01_design_v1.json','CPU_preparation_attempt1_stop_v1.json'}
            and not any((ROOT/p).exists() for p in (ADAPTER,RUNTIME,TARGET,SUPPORT)),'Resume only stopped CPU generator before any worker/source')
    else:c.require(not OUT.exists(),'Fresh CPU preparation')
    scope=read(PREV+'/next_CPU_direction01_adapter_preparation_scope_v1.json')
    for b in scope['input_bindings']:c.require(bind(b['path'])==b,'Bound CPU design input '+b['path'])
    selection=read(scope['input_bindings'][0]['path']);base=read(BASE+'/execution_plan_v1.json')
    catalog=read(base['direction_catalog_binding']['path']);selected=catalog['directions'][1]
    c.require(selection['selected_existing_direction']['index']==1 and not scope['automatic_GPU_execution'],'Fixed direction1 CPU preparation')
    if not resume:OUT.mkdir()
    design=read('logs/e529_common_anchor_direction00_adapter_20261020/two_case_same_E521_direction00_design_v1.json')
    design=copy.deepcopy(design);design.update(existing_direction=selected,existing_direction_index=1,
        normalized_direction_named_digest=base['normalized_direction_named_digests'][1],
        status='CPU_ADAPTER_DESIGN_TWO_CASES_SAME_E521_EXISTING_DIRECTION01',actual_E521_JVP_runtime_or_operator_coverage=False,
        actual_execution_entry_ready=False,information_design_binding=scope['input_bindings'][0],
        no_automatic_other_cases_or23_directions=True,selection_rule=selection['selection_rule'])
    design.pop('historical_E470_direction0_actual_cost_binding',None)
    design['actual_E534_direction0_cost_bindings']=[bind(BASE+'/'+p+'/GPU_worker_result_v1.json') for p in ('Scott_GPU','Wayne_GPU')]
    if resume:
        c.require(read(NS+'/two_case_same_E521_direction01_design_v1.json')==design,'Original design unchanged after CPU generator repair')
        db=bind(NS+'/two_case_same_E521_direction01_design_v1.json')
    else:db=save('two_case_same_E521_direction01_design_v1.json',design)
    for path,text in list(zip((ADAPTER,RUNTIME,TARGET),build(db)))+[(SUPPORT,build_support())]:
        with (ROOT/path).open('x',encoding='utf8',newline='\n') as f:f.write(text)
    from assets import strict_common_anchor_runtime_e537_v1 as runtime
    from assets import direction01_CPU_support_e537_v1 as support
    new=copy.deepcopy(base);new.pop('normalized_direction0_digest')
    new.update(normalized_direction1_digest=design['normalized_direction_named_digest'],
        status='PREPARED_STRICT_TWO_CASE_SAME_E521_DIRECTION01',actual_GPU_runtime_exercised=False,
        current_direction_index=1,direction01_design_binding=db)
    env=read('logs/e533_strict_GPU_read_boundary_20261020/worker_environment_contract_v1.json')
    eb=save('worker_environment_contract_v1.json',env)
    paths=[SOURCE,'assets/build_e537_direction01_pipeline_v1.py',ADAPTER,RUNTIME,TARGET,SUPPORT]
    new['sources']=base['sources']+[c.snapshot(x) for x in paths]
    new['small_inputs']=base['small_inputs']+[c.snapshot(db['path'])]
    new['worker_bindings']=list({b['path']:b for b in base['worker_bindings']+[bind(x) for x in paths]+[db,eb]}.values())
    split=partition(new);new['parent_integrity_bindings']=split['CPU_parent_before_after_integrity_bindings']
    pb=save('prepared_two_case_JVP_execution_plan_v1.json',new)
    physical=read(new['physical_plan_binding']['path'])
    replay_bindings=[bind(BASE+'/execution_plan_v1.json'),new['response_numeric_binding'],selected['JVP_capture_binding']]
    replay_bindings += [physical['inputs'][key]['binding'] for key in ('arrays','model','bank','anchor_native')]
    replay_bindings += [db]+[spec['fixed_primal_reference_binding'] for spec in new['case_specs']]
    # All bindings here are small scientific archives or source/plan files; no large parameter maps/checkpoint.
    cp=save('CPU_plan_v1.json',dict(prepared_plan_binding=pb,original_plan_binding=bind(BASE+'/execution_plan_v1.json'),
        response_numeric_binding=new['response_numeric_binding'],bindings=replay_bindings))
    support.owned(cp,'--cpu-worker');support.owned(cp,'--boundary-worker')
    support.test_guard('STOP');support.test_guard('DEADLINE')
    replay=read(NS+'/CPU_actual_historical_direction01_replay_v1.json')
    reject=read(NS+'/CPU_historical_direction01_current_reference_rejections_v1.json')
    c.require(replay['native_signed_responses']==346 and replay['physical_primitive_responses']==5985
        and len(reject['cases'])==2 and all(r['rejected'] for r in reject['cases']),'Actual direction1 replay and both negative reference tests')
    # The numerical response helper is literally the same frozen file; only the selected tangent and source labels change.
    for path,text in zip((ADAPTER,RUNTIME,TARGET),build(db)):
        c.require((ROOT/path).read_text('utf8')==text,'Reproducible direction1 derivation')
    c.require((ROOT/SUPPORT).read_text('utf8')==build_support(),'Reproducible actual CPU acceptance derivation')
    old_adapter=(ROOT/'assets/common_anchor_direction00_e529_v1.py').read_text('utf8')
    new_adapter=(ROOT/ADAPTER).read_text('utf8')
    def fn(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    for name in ('bound_bytes','load_reference','validate_capture'):
        c.require(ast.dump(fn(old_adapter,name))==ast.dump(fn(new_adapter,name)),'Original reference selection and byte/dtype validation unchanged')
    old_roll=fn(old_adapter,'run_same_point_direction');new_roll=fn(new_adapter,'run_same_point_direction')
    # Remove only direction-receipt guard strings/index and docstring to compare all executed RK4/history math.
    def rollout_body(node):
        start=next(i for i,n in enumerate(node.body) if isinstance(n,ast.Import))
        return [ast.dump(n) for n in node.body[start:]]
    c.require(rollout_body(old_roll)==rollout_body(new_roll),'Entire actual forward AD/RK4/history and restoration body unchanged')
    old_worker=(ROOT/'assets/execute_e534_strict_common_anchor_direction00_v1.py').read_text('utf8')
    expected=old_worker.replace('assets.strict_common_anchor_runtime_e533_v1','assets.strict_common_anchor_runtime_e537_v1').replace('assets.common_anchor_direction00_e529_v1','assets.common_anchor_direction01_e537_v1').replace('direction00','direction01').replace('DIRECTION00','DIRECTION01').replace('direction0 JVP','direction1 JVP')
    expected=expected.replace("    b=save('case173_and5985_directional_response_v1.json',result)","    result['status']='COMPLETE_ONE_CASE_SAME_POINT_DIRECTION01_RESPONSE'\n    b=save('case173_and5985_directional_response_v1.json',result)")
    c.require((ROOT/TARGET).read_text('utf8')==expected,'GPU/CPU workers change only bound imports and direction labels')
    c.require(runtime.deadline_check.__code__.co_code==__import__('assets.strict_common_anchor_runtime_e533_v1',fromlist=['deadline_check']).deadline_check.__code__.co_code,'Original deadline bytecode')
    outcomes=[];exits=[]
    for stage in ('REPLAY_CPU','BOUNDARY_CPU','STOP','DEADLINE'):
        row=read(NS+'/'+stage+'_owned_outcome_v1.json')
        c.require(not row['errors'] and row['resources_closed'] and runtime.closed(row['owned_cleanup']),'Every original CPU phase resources closed')
        proc=row['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
        outcomes.append(bind(NS+'/'+stage+'_owned_outcome_v1.json'))
    for b in new['parent_integrity_bindings']:c.require(bind(b['path'])==b,'Parent full integrity inputs unchanged')
    c.require(sum(runtime.WATCH.values())+150==2070 and new['owner_seconds']==2100 and not runtime.OUT.exists(),'2100-second plan, GPU not started')
    for b in replay_bindings:c.require(bind(b['path'])==b,'Replay inputs preserved')
    independent=save('independent_pipeline_preflight_v1.json',dict(status='PASS_E537_DIRECTION01_ACTUAL_CPU_PREFLIGHT',
        ready_for_named_two_case_JVP=True,prepared_plan_binding=pb,actual_historical_replay_binding=bind(NS+'/CPU_actual_historical_direction01_replay_v1.json'),
        negative_current_reference_binding=bind(NS+'/CPU_historical_direction01_current_reference_rejections_v1.json'),
        production_read_boundary_binding=bind(NS+'/CPU_actual_read_boundary_review_v1.json'),owned_outcome_bindings=outcomes,
        original_process_exit_facts=exits,existing_direction_index=1,real_RK4_history_math_unchanged=True,
        actual_GPU_forward_or_AD_this_stage=False,new_GPU_calls=0,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,
        full_local_protection_now_explicit_in_parent_readback=True))
    next_scope=save('next_two_case_direction01_GPU_scope_v1.json',dict(status='READY_NAMED_STRICT_TWO_CASE_DIRECTION01',
        prepared_plan_binding=pb,independent_preflight_binding=independent,input_bindings=[pb,independent]+new['worker_bindings'],
        scope='A later continuation may launch one named strict direction1 pair at unchanged E521, Scott GPU/CPU then Wayne GPU/CPU and independent readback. Reuse E534 direction0 without rerun. No new point, direction vector, solve, training, automatic retry or later batch.',
        owner_seconds=2100,maximum_real_JVPs=2,new_parameter_points=0,new_coefficients=0,optimizer_updates=0,automatic_retries=0,
        minimum_free_GPU_MiB=10240,minimum_available_host_bytes=16<<30,resource_preflight_does_not_consume_case=True))
    save('CPU_preparation_completion_v1.json',dict(status='COMPLETE_E537_DIRECTION01_PIPELINE_PREPARATION',input_bindings=scope['input_bindings'],
        prepared_plan_binding=pb,independent_binding=independent,next_scope_binding=next_scope,sources=paths,new_GPU_calls=0,
        original_process_exit_facts=exits,original_results_unchanged=True))
    print(json.dumps(dict(status='PASS_E537_CPU_PREPARATION',ready_for_later_named_run=True,new_GPU_calls=0,resources_closed=True)))


if __name__=='__main__':main()
