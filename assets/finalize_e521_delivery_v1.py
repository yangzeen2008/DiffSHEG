"""Freeze one actual reserve candidate, all original guards and two comparisons."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e521_fixed_reserve_candidate_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();plan=p.load('execution_plan_v1.json');out=p.load('actual_outcome_v1.json')
    audit=p.load('independent_serialized_output_and_original_gates_readback_v1.json')
    gpu=p.load('GPU_worker_result_v1.json');cpu=p.load('CPU_review_v1.json')
    p.require(not out['errors'] and audit['full_execution_complete']
              and audit['actual_point_passed']==out['actual_point_passed']==cpu['actual_point_passed'],
              'Execution complete independently of scientific acceptance')
    p.require(audit['original_physical_sides_checked']==11970 and audit['OR_alternatives']==13680
        and len(audit['all173_original_native_decisions'])==len(audit['all173_actual_changes_from_E470'])==len(audit['all173_actual_changes_from_E515'])==173
        and audit['new_unique_parameter_points']==1 and audit['new_VJP_calls']==audit['new_JVP_calls']==audit['optimizer_updates']==0,
        'One original full-case forward, both comparisons and every original guard')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    for key in ('raw_binding','capture_binding','construction_binding'):
        b=gpu[key];p.require(p.c.snapshot(b['path'])['binding']==b,'Durable one-point output unchanged')
    scalar=p.read(plan['correction_coefficient_binding']['path']);made=p.read(gpu['construction_binding']['path'])
    expected=p.read('logs/e519_exact_empirical_reserve_witness_20261020/admitted_serialized_conditional_coefficient_contract_v1.json')
    p.require(scalar==expected and made['serialized_coefficient_bytes_hex']==scalar['coefficient_bytes_hex']
        and made['base_E470_parameter_named_digest']==p.read(plan['E470_construction_binding']['path'])['candidate_parameter_named_digest'],
        'Same E519 scalar bytes applied once to verified E470 start')
    replay=p.read(p.PREP+'/real_E515_saved_output_replay_v1.json')
    p.require(replay['all_actual_values_and_original_guard_records_exact'] and replay['all173_E515_comparison_changes_zero'],
        'Real saved E515 evaluator replay independently admitted')
    exits=[]
    for path in (p.PREP+'/CPU_owned_outcome_v1.json',p.NS+'/GPU_owned_phase_outcome_v1.json',p.NS+'/CPU_owned_phase_outcome_v1.json'):
        o=p.read(path);p.require(not o['errors'] and o['resources_closed'] and closed(o['owned_cleanup']),'Every original process, Job and physical handle closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    scope=p.load('next_CPU_saved_reserve_candidate_analysis_scope_v1.json')
    for b in scope['input_bindings']:p.require(p.c.snapshot(b['path'])['binding']==b,'Fixed next CPU-only analysis input')
    for key in ('new_GPU_calls','new_parameter_points','new_output_points','new_solver_calls','new_coefficients','optimizer_updates'):
        p.require(scope[key]==0,'No automatic extra work: '+key)
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.require(r.returncode==0,'Delivery check passed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    nvidia=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[]
    for ns in (p.PREP,p.NS):files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files += ['assets/'+n for n in ('build_e520_fixed_reserve_pipeline_v1.py','prepare_e520_fixed_reserve_pipeline_v1.py',
        'review_e520_fixed_reserve_candidate_v1.py','audit_e520_fixed_reserve_preflight_v1.py','execute_e521_fixed_reserve_candidate_v1.py',
        'audit_e521_fixed_reserve_candidate_v1.py','publish_e521_fixed_reserve_candidate_v1.py','finalize_e521_delivery_v1.py',
        'fixed_E470_affine_correction_e513_v1.py','review_e514_fixed_correction_output_v1.py')]+DOCS
    p.require(not any(path.endswith('/post_delivery_check_v1.json') for path in files),'Fresh once-only actual receipt')
    p.save('post_delivery_check_v1.json',dict(status='PASS_E520_E521_SINGLE_ACTUAL_RESERVE_CANDIDATE_AND_ALL_ORIGINAL_GATES_DELIVERED',
        bindings=[p.c.snapshot(path)['binding'] for path in files],actual_point_passed=audit['actual_point_passed'],
        passed_native173=audit['passed_native173'],passed_canonical42=audit['passed_canonical42'],passed_floor1440=audit['passed_floor1440'],
        failed_physical_sides=len(audit['all_failed_physical_sides']),OR_groups_passed=sum(g['passed'] for g in audit['OR_groups']),
        E515_resolved_failed_metrics=len(audit['E515_resolved_failed_metrics']),E515_original169_retained=len(audit['E515_original169_passed_metrics_retained']),
        E515_newly_failed_metrics=len(audit['E515_newly_failed_metrics']),E515_numeric_worsenings=len(audit['all173_numeric_worsenings_from_E515']),
        original_sources_model_trainer_manuscript_and_inputs_preserved=True,original_process_exit_facts=exits,
        new_unique_parameter_points=1,new_GPU_forward_cases=1,new_solver_calls=0,new_JVP_calls=0,new_VJP_calls=0,optimizer_updates=0,
        automatic_retries=0,checkpoint_promoted=False,default_inference_changed=False,broader_case_quality_evaluated=False,
        next_work='CPU-only saved actual outputs, original guards and empirical-reserve residual diagnosis, no second actual point',
        workbench_update=update,workbench_check=check,diff_check=diff,post_cleanup_nvidia=nvidia))
    print(json.dumps(dict(status='PASS_E520_E521_DELIVERY',files=len(files),actual_point_passed=audit['actual_point_passed'],
        passed_native173=audit['passed_native173'],original_process_exit_facts=exits,broken_links=0,diff_check_exit=0)))


if __name__=='__main__':main()
