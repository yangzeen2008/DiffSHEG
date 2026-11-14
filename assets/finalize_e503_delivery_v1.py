"""Freeze actual eleventh-column delivery, checks and original process exits."""
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e503_same_point_direction00_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed
PREP='logs/e502_existing_direction00_preparation_20261020'
DOCS=['PROGRESS.md','PAPER_WORKBENCH.md','paper-workbench/tasks.md','paper-workbench/experiments.md','paper-workbench/DASHBOARD.md']


def main():
    p.c.framework_free();out=p.load('actual_outcome_v1.json');plan=p.load('execution_plan_v1.json')
    result=p.load('eleven_current_columns_comparison_result_v1.json')
    audit=p.load('independent_eleven_column_extension_readback_v1.json')
    p.require(not out['errors'] and audit['original_model_trainer_manuscript_and_inputs_preserved'],'Real pipeline and independent review completed')
    exits=[]
    for path in (PREP+'/CPU_owned_outcome_v1.json',p.NS+'/GPU_owned_phase_outcome_v1.json',p.NS+'/CPU_owned_phase_outcome_v1.json'):
        o=p.read(path);p.require(not o['errors'] and closed(o['owned_cleanup']),'Original native resources closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    def command(args):
        r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf8',timeout=30,creationflags=subprocess.CREATE_NO_WINDOW)
        p.require(r.returncode==0,'Delivery check completed: '+args[-1])
        return dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    update=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','update'])
    check=command([str(ROOT/'.venv/Scripts/python.exe'),'-B','-X','utf8','paper-workbench/tools/workbench.py','check'])
    diff=command(['git','-c','core.quotepath=false','diff','--check','--']+DOCS)
    p.require('broken links     : 0' in update['stdout'],'No broken workbench links')
    nvidia=command(['nvidia-smi','--query-gpu=uuid,name,memory.free','--format=csv,noheader,nounits'])
    files=[]
    for ns in (PREP,p.NS):
        files += [x.relative_to(ROOT).as_posix() for x in sorted((ROOT/ns).iterdir()) if x.is_file()]
    files += ['assets/'+s for s in (
        'build_e502_existing_direction00_v1.py','prepare_e502_existing_direction00_v1.py',
        'same_point_direction00_jvp_e502_v1.py','current_point_response_e502_v1.py',
        'audit_e502_direction00_preflight_v1.py','execute_e503_same_point_direction00_v1.py',
        'finalize_e503_same_point_direction00_v1.py','compare_e503_eleven_current_columns_v1.py',
        'audit_e503_eleven_column_extension_v1.py','publish_e503_real_direction00_v1.py','finalize_e503_delivery_v1.py')]+DOCS
    p.require(not any(x.endswith('/post_delivery_check_v1.json') for x in files),'Fresh once-only delivery')
    bindings=[p.c.snapshot(x)['binding'] for x in files]
    p.save('post_delivery_check_v1.json',dict(
        status='PASS_E502_E503_REAL_DIRECTION00_ELEVEN_CURRENT_COLUMNS_AND_PASSED_MOUTH_GUARD_RESPONSE_DELIVERED',
        bindings=bindings,current_existing_direction_indices=[6,21,9,20,1,13,2,10,4,22,0],
        selected_eleven_row_rank=result['selected_eleven_row_rank'],
        current00_weighted_slack_slope=result['current00_weighted_slack_slope'],
        old_certificate_still_proves_eleven_column_infeasibility=result['old_certificate_still_proves_eleven_column_infeasibility'],
        current00_left_arm_native_error_derivative=audit['arm_native_lineages']['left_arm']['direction00_plus_native_error_derivative'],
        current00_right_arm_native_error_derivative=audit['arm_native_lineages']['right_arm']['direction00_plus_native_error_derivative'],
        current00_eye_native_error_derivative=audit['direction00_eye_native_error_derivative'],
        current00_full_mouth_native_error_derivative=audit['mouth_native_lineage']['direction00_plus_native_error_derivative'],
        original_three_selected_passed_guards_still_passed=audit['original_three_selected_passed_guards_still_passed'],
        passed_native_lineages=audit['passed_native_lineages'],
        current00_left_finger_seam_pose_error_derivative=audit['direction00_left_finger_seam_pose_error_derivative'],
        original_process_exit_facts=exits,original_sources_model_trainer_manuscript_and_inputs_preserved=True,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_unique_parameter_points=0,
        raw_normalization_sign=1,existing_orientation=1,
        actual_direction_metric='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers',
        selected_right_finger0_10_native=audit['selected_right_finger0_10_native'],
        legacy_protocol_uses_unchanged_shared_numeric_binding=p.read(PREP+'/independent_direction00_preflight_readback_v1.json')['unchanged_shared_numeric_binding'],
        new_gradient_directions=0,new_parameter_JVPs_this_case=1,new_solver_calls=0,optimizer_updates=0,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        full23_current_matrix_available=False,workbench_update=update,workbench_check=check,diff_check=diff,
        post_cleanup_nvidia=nvidia))
    print(json.dumps(dict(status='PASS_E502_E503_DELIVERY',files=len(bindings),exits=exits,
        workbench_broken_links=0,diff_check_exit=0),ensure_ascii=False))


if __name__=='__main__':main()
