"""Freeze the actual native4 CPU executor and test original archive/STOP lifecycles."""
from pathlib import Path
import ast, json, os, sys, time, uuid
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e555_two_case_native4_cotangent_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
SOURCE='assets/prepare_e555_two_case_native4_cotangent_v1.py'
PREV='logs/e554_cross_case_certificate_information_design_20261020'


def main():
    p.c.framework_free();scope_path=PREV+'/next_CPU_two_case_native4_execution_scope_v1.json';scope=p.read(scope_path)
    for b in scope['input_bindings']:p.check(b)
    receipt=p.read(PREV+'/post_delivery_check_v1.json')
    for b in receipt['bindings']:
        if b['path'].startswith(PREV+'/'):p.check(b)
    design_binding=p.read(PREV+'/CPU_completion_v1.json')['cotangent_design_binding'];design=p.read(design_binding['path'])
    original=p.read('logs/e551_current_gradient_two_case_response_20261020/execution_plan_v1.json')
    environment_binding=p.bind('logs/e537_direction01_pipeline_preparation_20261020/worker_environment_contract_v1.json')
    environment=p.read(environment_binding['path']);arrays=scope['future_array_bindings']
    p.c.require(len(arrays)==10 and len({b['path'] for b in arrays})==10 and design['maximum_CPU_output_autograd_calls']==1,'Ten distinct original CPU inputs and one prospective AD')
    sources=[SOURCE,p.SOURCE,'assets/cross_case_output_worker_e555_v1.py','assets/cross_case_output_geometry_e555_v1.py',
        'assets/cpu_archive_boundary_e555_v1.py','assets/audit_e376_saved_anchor_fixed_point_v1.py','assets/worker_platform_cache_e390_v1.py']
    for path in sources:compile((ROOT/path).read_text('utf8'),path,'exec')
    tree=ast.parse((ROOT/sources[2]).read_text('utf8'))
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='grad']
    p.c.require(len(calls)==1,'One explicit CPU output-autograd call site')
    geometry=(ROOT/sources[3]).read_text('utf8')
    p.c.require(geometry.count("elif row['component']=='face_acceleration':")==2 and 'np.add.at(velocity_adjoint' in geometry
        and 'minimum_principal_log_pi_gap=min(margins) if margins else None' in geometry,'Actual forward/transpose acceleration and face-only branch handling')
    inputs=list({b['path']:b for b in [p.bind(scope_path)]+scope['input_bindings']+arrays+[environment_binding,
        original['platform_binding'],original['original_runtime_protocol_binding']]+[p.bind(x) for x in sources]}.values())
    for b in inputs:p.check(b)
    (ROOT/p.PREP).mkdir(exist_ok=False)
    preparation=p.save(ROOT/p.PREP,'preparation_plan_v1.json',dict(input_bindings=inputs,array_bindings=arrays,blocked_parameter_paths=original['blocked_parameter_paths']))
    p.test_guard('STOP',environment);p.test_guard('DEADLINE',environment)
    start=time.monotonic_ns();token=dict(parent_pid=os.getpid(),nonce=uuid.uuid4().hex,owner_start_ns=start,owner_deadline_ns=start+120*10**9)
    p.save(ROOT/p.PREP,'archive_token_v1.json',token)
    archive=p.owned(ROOT/p.PREP,'ARCHIVE',['--archive-worker'],token,environment)
    p.c.require(not archive['errors'] and archive['resources_closed'],'Actual ten-input archive policy and owned cleanup')
    policy=p.read(p.PREP+'/archive_boundary_preflight_result_v1.json')
    p.c.require(len(policy['denied_operations'])==6 and policy['policy']['input_count']==10,'Six actual denied opens and one exclusive reference copy')
    exits=[]
    for phase in ('STOP','DEADLINE','ARCHIVE'):
        out=p.read(p.PREP+'/'+phase+'_owned_outcome_v1.json');p.c.require(not out['errors'] and p.closed(out['owned_cleanup']),'Actual preflight original cleanup')
        proc=out['owned_cleanup']['popen_close']['original_process'];exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for b in inputs:p.check(b)
    ready=p.save(ROOT/p.PREP,'ready_CPU_native4_execution_plan_v1.json',dict(status='READY_ONE_TWO_LEAF_CPU_NATIVE4_AD',
        input_bindings=inputs,design_binding=design_binding,array_bindings=arrays,blocked_parameter_paths=original['blocked_parameter_paths'],
        platform_binding=original['platform_binding'],original_runtime_protocol_binding=original['original_runtime_protocol_binding'],
        environment_binding=environment_binding,maximum_CPU_output_AD_calls=1,owner_seconds=120,worker_seconds=90,host_RSS_bytes=2<<30,
        no_GPU_or_parameter_AD=True,independent_no_Torch_readback_required=True))
    independent=p.save(ROOT/p.PREP,'actual_CPU_preflight_v1.json',dict(status='PASS_E555_SOURCE_ARCHIVE_AND_NATIVE_LIFECYCLE',
        plan_binding=ready,preparation_binding=preparation,production_AD_call_sites=1,actual_original_process_exit_facts=exits,
        actual_archive_result_binding=p.bind(p.PREP+'/archive_boundary_preflight_result_v1.json'),CPU_output_AD_calls=0,new_GPU_calls=0))
    p.save(ROOT/p.PREP,'ready_one_CPU_native4_execution_scope_v1.json',dict(status='READY_DIRECT_ONE_CPU_NATIVE4_EXECUTION',
        plan_binding=ready,independent_binding=independent,input_bindings=[ready,independent]+inputs,maximum_CPU_output_AD_calls=1,new_GPU_calls=0))
    print(json.dumps(dict(status='PASS_E555_CPU_PREFLIGHT',actual_owned_processes_closed=3,actual_archive_denials=6,CPU_output_AD_calls=0)))


if __name__=='__main__':main()
