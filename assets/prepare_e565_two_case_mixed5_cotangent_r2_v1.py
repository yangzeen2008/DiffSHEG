"""Freeze the actual mixed5 CPU executor and test original archive/STOP lifecycles."""
from pathlib import Path
import ast, json, os, sys, time, uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e565_two_case_mixed5_cotangent_r2_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/prepare_e565_two_case_mixed5_cotangent_r2_v1.py'
PREV='logs/e564_mixed_certificate_information_design_20261020'


def main():
    p.c.framework_free();scope_path=PREV+'/next_CPU_mixed5_output_preparation_scope_v1.json';scope=p.read(scope_path)
    for b in scope['input_bindings']:p.check(b)
    receipt=p.read(PREV+'/post_delivery_check_v1.json')
    for b in receipt['bindings']:
        if b['path'].startswith(PREV+'/'):p.check(b)
    design_binding=p.read(PREV+'/CPU_completion_v1.json')['design_binding'];design=p.read(design_binding['path'])
    original=p.read('logs/e561_shared_gradient_two_case_response_20261020/execution_plan_v1.json')
    environment_binding=p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    environment=p.read(environment_binding['path']);arrays=scope['future_array_bindings']
    p.c.require(len(arrays)==13 and len({b['path'] for b in arrays})==13 and design['maximum_CPU_output_autograd_calls']==1,'Thirteen distinct original CPU inputs and one prospective AD')
    sources=[SOURCE,p.SOURCE,'assets/repair_e565_mixed5_postcheck_r2_v1.py','assets/derive_e565_mixed5_output_v1.py','assets/cross_case_output_worker_e555_v1.py','assets/cross_case_output_geometry_e555_v1.py','assets/mixed_output_worker_e565_r2_v1.py','assets/mixed_output_geometry_e565_v1.py',
        'assets/cpu_archive_boundary_e555_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/worker_platform_cache_e390_v1.py']
    for path in sources:compile((ROOT/path).read_text('utf8'),path,'exec')
    tree=ast.parse((ROOT/'assets/mixed_output_worker_e565_r2_v1.py').read_text('utf8'))
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='grad']
    p.c.require(len(calls)==1,'One explicit CPU output-autograd call site')
    geometry=(ROOT/'assets/mixed_output_geometry_e565_v1.py').read_text('utf8')
    p.c.require(geometry.count("elif row['component']=='gesture_jerk':")==2 and geometry.count("elif kind=='native_face_extreme':")==2 and geometry.count("elif kind=='raw_face':")==2,'Both real scalar and independent transpose branches present')
    inputs=list({b['path']:b for b in [p.bind(scope_path)]+scope['input_bindings']+arrays+[environment_binding,
        original['platform_binding'],original['original_runtime_protocol_binding']]+[p.bind(x) for x in sources]}.values())
    for b in inputs:p.check(b)
    (ROOT/p.PREP).mkdir(exist_ok=False)
    old_seed=p.read('logs/e555_two_case_native4_output_cotangent_20261020/admitted_two_case_native4_output_seeds_v1.json')['array_binding']
    p.c.require(old_seed in arrays,'Exactly declared old Scott witness archive')
    rules=p.read(design['numerical_contract_binding']['path'])
    numeric_rules=dict(value_abs=rules['value_abs'],value_rel=rules['value_rel'],primitive_slope_abs=rules['slope_abs'],primitive_slope_rel=rules['slope_rel'],normal_coordinate_abs=1e-10,normal_coordinate_rel=1e-8)
    cpu_plan=dict(input_bindings=inputs,array_bindings=arrays,blocked_parameter_paths=original['blocked_parameter_paths'],
        design_binding=design_binding,platform_binding=original['platform_binding'],original_runtime_protocol_binding=original['original_runtime_protocol_binding'],
        environment_binding=environment_binding,numeric_rules=numeric_rules,old_seed_array_binding=old_seed,
        maximum_CPU_output_AD_calls=1,owner_seconds=180,worker_seconds=120,host_RSS_bytes=2<<30,no_GPU_or_parameter_AD=True,independent_no_Torch_readback_required=True)
    preparation=p.save(ROOT/p.PREP,'preparation_plan_v1.json',cpu_plan)
    p.test_guard('STOP',environment);p.test_guard('DEADLINE',environment)
    start=time.monotonic_ns();token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+180*10**9)
    p.save(ROOT/p.PREP,'archive_token_v1.json',token)
    archive=p.owned(ROOT/p.PREP,'ARCHIVE',['--archive-worker'],token,environment)
    p.c.require(not archive['errors'] and archive['resources_closed'],'Actual thirteen-input archive policy and owned cleanup')
    policy=p.read(p.PREP+'/archive_boundary_preflight_result_v1.json')
    p.c.require(len(policy['denied_operations'])==6 and policy['policy']['input_count']==13,'Six actual denied opens and one exclusive reference copy')
    numeric_plan=p.save(ROOT/p.PREP,'CPU_plan_v1.json',cpu_plan);start=time.monotonic_ns()
    numeric_token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+180*10**9,plan_binding=numeric_plan)
    p.save(ROOT/p.PREP,'run_consumed_v1.json',numeric_token)
    numeric=p.owned(ROOT/p.PREP,'NUMERIC',['--numeric-worker'],numeric_token,environment)
    p.c.require(not numeric['errors'] and numeric['resources_closed'],'Real numeric no-AD preflight and original resources closed')
    numerical=p.read(p.PREP+'/numerical_preflight_result_v1.json')
    p.c.require(numerical['CPU_output_AD_calls']==0 and numerical['individual_pair_count']==20 and numerical['case_term_counts']==[2,3],'All actual five values/twenty products before AD')
    exits=[]
    for phase in ('STOP','DEADLINE','ARCHIVE','NUMERIC'):
        out=p.read(p.PREP+'/'+phase+'_owned_outcome_v1.json');p.c.require(not out['errors'] and p.closed(out['owned_cleanup']),'Actual preflight original cleanup')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for b in inputs:p.check(b)
    ready=p.save(ROOT/p.PREP,'ready_CPU_mixed5_execution_plan_v1.json',dict(cpu_plan,status='READY_ONE_TWO_LEAF_CPU_MIXED5_AD'))
    independent=p.save(ROOT/p.PREP,'actual_CPU_preflight_v1.json',dict(status='PASS_E565_SOURCE_ARCHIVE_AND_NATIVE_LIFECYCLE',
        plan_binding=ready,preparation_binding=preparation,production_AD_call_sites=1,actual_original_process_exit_facts=exits,
        actual_archive_result_binding=p.bind(p.PREP+'/archive_boundary_preflight_result_v1.json'),CPU_output_AD_calls=0,new_GPU_calls=0))
    p.save(ROOT/p.PREP,'ready_one_CPU_mixed5_execution_scope_v1.json',dict(status='READY_DIRECT_ONE_CPU_MIXED5_EXECUTION',
        plan_binding=ready,independent_binding=independent,input_bindings=[ready,independent]+inputs,maximum_CPU_output_AD_calls=1,new_GPU_calls=0))
    print(json.dumps(dict(status='PASS_E565_CPU_PREFLIGHT',actual_owned_processes_closed=4,actual_archive_denials=6,CPU_output_AD_calls=0)))


if __name__=='__main__':main()
