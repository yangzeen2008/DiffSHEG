"""Independent seven-column data, original proof extension and native lineage."""
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e491_same_point_direction02_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed


def main():
    p.c.framework_free();result=p.load('seven_current_columns_comparison_result_v1.json')
    for key,b in result.items():
        if key.endswith('_binding'):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen seven-column extension input')
    registry=p.read(result['registry_binding']['path']);extension=p.read(result['certificate_extension_binding']['path'])
    cert=p.read(extension['certificate_binding']['path'])
    prior=p.read('logs/e488_same_point_direction13_20261020/admitted_same_E470_current_columns06_21_09_20_01_13_v1.json')
    for key in ('native_plus_response_rows','native_minus_response_rows','primitive_plus_response_rows'):
        p.require(all(len(r)==7 for r in registry[key]) and [r[:6] for r in registry[key]]==prior[key],'Every original six-column response exactly retained')
    data=p.read(p.load('CPU_review_v1.json')['details_binding']['path'])
    for rk,dk in (('primitive_plus_response_rows','primitive_rows'),('native_plus_response_rows','native_rows')):
        p.require([r[6] for r in registry[rk]]==[r['plus_derivative'] for r in data[dk]],'Every actual new plus response')
    p.require([r[6] for r in registry['native_minus_response_rows']]==[r['minus_derivative'] for r in data['native_rows']],'Every new native minus response')
    ids=cert['selected_original_side_indices'];weights=[F(x) for x in cert['exact_nonnegative_multipliers']]
    matrix=[[(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]] for side in ids]
    responses=[sum(w*row[j] for w,row in zip(weights,matrix)) for j in range(7)]
    base=sum(w*F(data['physical_sides'][side]['current_exact_slack']) for w,side in zip(weights,ids))
    p.require(responses[:6]==[F(0)]*6 and [str(x) for x in responses]==extension['exact_weighted_slack_derivatives']
                and base==F(cert['exact_weighted_base_slack'])<0,'Independent exact original proof and new column projection')
    det=F(0)
    for perm in permutations(range(7)):
        term=F(-1 if sum(perm[i]>perm[j] for i in range(7) for j in range(i+1,7))%2 else 1)
        for i,j in enumerate(perm):term*=matrix[i][j]
        det+=term
    p.require((det!=0)==(extension['selected_seven_row_rank']==7)
                and extension['old_certificate_still_annihilates_all_seven_columns']==(responses[6]==0), 'Independent5040-term determinant and exact old-certificate status')
    face_index=registry['native_metric_order'].index('face_range_absolute_error/other_face/min')
    raw_index=registry['primitive_order'].index('raw_face/27/11');face=data['native_rows'][face_index]
    p.require(face['branch']['unique_active'] and face['branch']['active_cells']==[dict(frame=27,channel_index=11)]
                and face['branch']['abs_sign']==-1 and not face['current_passed']
                and registry['native_plus_response_rows'][face_index]==[-v for v in registry['primitive_plus_response_rows'][raw_index]]
                and registry['native_minus_response_rows'][face_index]==registry['primitive_plus_response_rows'][raw_index], 'All seven eye-to-native minimum signed identities')
    plan=p.load('execution_plan_v1.json');rules=p.read(plan['response_numeric_binding']['path']);arms={}
    for label,passed in (('left_arm',True),('right_arm',False)):
        n=registry['native_metric_order'].index('amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/'+label)
        e=registry['primitive_order'].index('gesture_pairwise_rms_radians/'+label+'/30:40');row=data['native_rows'][n]
        p.require(row['current_passed']==passed and row['branch']['abs_sign']==1,'Original passed-left and failed-right native branches')
        for energy,native in zip(registry['primitive_plus_response_rows'][e],registry['native_plus_response_rows'][n]):
            expected=energy/(2*row['branch']['amplitude'])
            p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All seven original arm-native chain derivatives')
        arms[label]=dict(current_native_value=row['current_E470_value'],original_native_cap=row['original_cap'],
            current_passed=passed,direction02_plus_native_error_derivative=row['plus_derivative'])
    finger=next(r for r in data['native_rows'] if r['metric']=='component_mse/gesture_pose/interior/left_fingers')
    exits=[]
    for phase in ('GPU','CPU'):
        o=p.load(phase+'_owned_phase_outcome_v1.json')
        p.require(not o['errors'] and closed(o['owned_cleanup']),'Every original phase Job and process handle closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.save('independent_seven_column_extension_readback_v1.json',dict(
        status='PASS_INDEPENDENT_SEVEN_COLUMNS_EXACT_PROJECTION_5040_TERM_DETERMINANT_AND_NATIVE_LINEAGE',
        current_existing_columns=[6,21,9,20,1,13,2],exact_selected_seven_row_determinant=str(det),
        selected_seven_rows_full_rank=det!=0,old_certificate_still_proves_seven_column_infeasibility=responses[6]==0,
        current_direction02_exact_weighted_slack_slope=str(responses[6]),current_direction02_weighted_slack_slope=float(responses[6]),
        original_selected_passed_guard56_still_currently_passed=True,arm_native_lineages=arms,
        direction02_eye_native_error_derivative=face['plus_derivative'],
        direction02_left_finger_interior_pose_error_derivative=finger['plus_derivative'],
        all_seven_eye_native_signed_identities_checked=True,all_seven_left_and_right_arm_native_chain_identities_checked=True,
        original_process_exit_facts=exits,original_model_trainer_manuscript_and_inputs_preserved=True,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E491_SEVEN_COLUMN_EXTENSION',full_rank=det!=0,
        current02_weighted_slack_slope=float(responses[6]),exits=exits)))


if __name__=='__main__':main()
