"""Independent original-lifecycle and real saved-data readiness review."""
from pathlib import Path
import ast,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import prepare_e520_fixed_reserve_pipeline_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.build_e520_fixed_reserve_pipeline_v1 import build


def funcs(text):return {n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}


def main():
    p.c.framework_free();result=p.read(p.NS+'/CPU_preparation_result_v1.json')
    p.verify(result['prepared_plan_binding']);plan=p.read(result['prepared_plan_binding']['path'])
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.c.verify(row)
    replay=p.read(p.NS+'/real_E470_saved_output_replay_v1.json');out=p.read(p.NS+'/CPU_owned_outcome_v1.json')
    p.c.require(replay['all_actual_values_and_original_guard_records_exact']
                and replay['native_rows']==173 and replay['primitive_rows']==5985 and replay['original_sides']==11970
                and replay['OR_groups']==7 and replay['OR_alternatives']==13680 and not replay['CUDA_initialized']
                and replay['model_calls']==replay['new_parameter_points']==0 and replay['current_point_still_rejected'],
                'Actual E470 outputs replayed by real unchanged native evaluator and complete original physical guards')
    text=(ROOT/p.TARGET).read_text('utf8');p.c.require(text==build(),'Complete deterministic executor wiring independently checked')
    normalized=text.replace('E521_NONCE','E470_NONCE').replace('E521_PHASE','E470_PHASE')
    previous=funcs((ROOT/'assets/execute_e470_real_fixed_point_v2.py').read_text('utf8'));current=funcs(normalized)
    same=['arm','phase_job_helpers','worker_environment','verify_worker_environment','resource_inventory','owned_phase']
    for name in same:p.c.require(ast.dump(previous[name])==ast.dump(current[name]),'Original full resource/environment/token/cleanup function unchanged: '+name)
    from assets.prepare_e469_original_environment_v2 import setup_block
    p.c.require(ast.dump(setup_block(normalized,'gpu_worker'))==ast.dump(setup_block((ROOT/'assets/execute_e470_real_fixed_point_v2.py').read_text('utf8'),'gpu_worker')),
                'Original complete thread/determinism/TF32/cudnn/seed setup unchanged')
    calls=[n for n in ast.walk(current['gpu_worker']) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    constructor=[n for n in calls if n.func.id=='stream_corrected_E470_state']
    p.c.require(len(constructor)==1 and not any(n.func.id=='stream_fixed_candidate_state' for n in calls),
                'Exactly one corrected constructor entry; old point not used as corrected output')
    keys={k.arg:ast.unparse(k.value) for k in constructor[0].keywords}
    p.c.require(keys['expected_E470_receipt']=="read(plan['E470_construction_binding']['path'])"
                and keys['scalar_contract']=="read(plan['correction_coefficient_binding']['path'])",
                'Actual constructor receives fixed serialized scalars and verified E470 receipt')
    p.c.require("candidate_binding=plan['correction_coefficient_binding']" in text
                and 'physical_proxy_binding' not in text
                and 'from assets.review_e520_fixed_reserve_candidate_v1 import review' in text,
                'Actual output metadata and native review reference corrected point, no stale E463 proxy')
    replay515=p.read(p.NS+'/real_E515_saved_output_replay_v1.json')
    p.c.require(replay515['all_actual_values_and_original_guard_records_exact']
                and replay515['all173_E515_comparison_changes_zero'] and replay515['passed_native173']==169
                and replay515['failed_sides']==4 and replay515['new_parameter_points']==0
                and "E515_details=read(plan['E515_details_binding']['path'])" in text,
                'Real E515 saved replay and explicit bound comparison wiring')
    expected=p.read('logs/e519_exact_empirical_reserve_witness_20261020/admitted_serialized_conditional_coefficient_contract_v1.json')
    p.c.require(p.read(plan['correction_coefficient_binding']['path'])==expected
                and plan['E515_details_binding']['path'].startswith('logs/e515_fixed_correction_20261020/'),
                'New admitted E519 bytes, E515 used only for comparison')
    contract=p.read(plan['correction_coefficient_binding']['path'])
    p.c.require(contract['serialized_affine_contract_passed'] and len(contract['serialized_coefficients'])==13
                and plan['owner_seconds']==2100 and plan['field_cap']==800
                and plan['maximum_new_parameter_points']==1 and plan['automatic_retries']==0
                and not plan['training_authorized'],'Fixed point, original bounded single-case scope')
    p.c.require(p.read(plan['worker_environment_contract_binding']['path'])==p.read('logs/e469_original_environment_20261020_v2/worker_environment_contract_v1.json'),
                'Complete original environment contract preserved')
    p.c.require(not out['errors'] and out['resources_closed'] and p.closed(out['owned_cleanup']),'Original CPU preparation resources closed')
    proc=out['owned_cleanup']['popen_close']['original_process']
    fact=not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns']))
    b=p.save('independent_fixed_correction_preflight_v1.json',dict(
        status='PASS_INDEPENDENT_COMPLETE_FIXED_CORRECTION_PIPELINE_AND_REAL_SAVED_OUTPUT_REPLAY',
        pipeline_ready_for_one_case=True,unchanged_original_lifecycle_functions=same,
        original_complete_deterministic_setup_preserved=True,serialized_coefficient_contract_binding=plan['correction_coefficient_binding'],
        construction_is_from_verified_E470_bytes=True,old_E461_coefficients_not_replaced=True,
        actual_E470_173_and5985_replay_exact=True,no_stale_proxy_used_as_new_prediction=True,
        original_CPU_process_exit_fact=fact,actual_GPU_runtime_exercised=False,
        actual_corrected_point_materialized=False,new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,
        original_user_time_authorization_retained=True,resource_gate_required=True))
    p.save('next_one_GPU_fixed_parameter_forward_scope_v1.json',dict(
        status='PREPARED_ONE_FIXED_E470_CORRECTION_FORWARD_AND_ALL_ORIGINAL_NATIVE_GATES',
        CPU_readiness_outcome_binding=result['CPU_outcome_binding'],independent_preflight_binding=b,
        prepared_execution_plan_binding=result['prepared_plan_binding'],construction_design_binding=result['construction_design_binding'],
        scope='One actual E470-start fixed13 correction forward after current resource gates, followed by complete original CPU review and cleanup. No refit, step scan, new AD, optimizer, training, checkpoint promotion, holdout access or automatic retry. Existing time authorization retained. Scientific failure is reported with all gains and regressions; it does not trigger another actual point.'))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E520_READY_ONE_REAL_CASE',exit_fact=fact)))


if __name__=='__main__':main()
