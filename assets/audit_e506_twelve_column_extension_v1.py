"""Independent twelve-column data, original proof extension and native lineage."""
from pathlib import Path
from fractions import Fraction as F
from math import lcm,prod
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e506_same_point_direction16_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed


def integer_det(rows):
    """Fraction-free Bareiss; every division is independently checked exact."""
    a=[r[:] for r in rows];n=len(a);previous=1;sign=1
    for k in range(n-1):
        pivot=next((i for i in range(k,n) if a[i][k]),None)
        if pivot is None:return 0
        if pivot!=k:a[k],a[pivot]=a[pivot],a[k];sign=-sign
        diagonal=a[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                numerator=a[i][j]*diagonal-a[i][k]*a[k][j]
                p.c.require(numerator%previous==0,'Independent Bareiss division is exact')
                a[i][j]=numerator//previous
            a[i][k]=0
        previous=diagonal
    return sign*a[-1][-1]


def main():
    p.c.framework_free();result=p.load('twelve_current_columns_comparison_result_v1.json')
    for key,b in result.items():
        if key.endswith('_binding'):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen twelve-column extension input')
    registry=p.read(result['registry_binding']['path']);extension=p.read(result['certificate_extension_binding']['path'])
    cert=p.read(extension['certificate_binding']['path'])
    prior=p.read('logs/e503_same_point_direction00_20261020/admitted_same_E470_current_columns06_21_09_20_01_13_02_10_04_22_00_v1.json')
    for key in ('native_plus_response_rows','native_minus_response_rows','primitive_plus_response_rows'):
        p.require(all(len(r)==12 for r in registry[key]) and [r[:11] for r in registry[key]]==prior[key],'Every original twelve-column response exactly retained')
    data=p.read(p.load('CPU_review_v1.json')['details_binding']['path'])
    gpu=p.load('GPU_worker_result_v1.json');direction=p.read(gpu['direction_binding']['path'])
    p.require(direction['existing_direction_index']==16 and direction['raw_normalization_sign']==1
                and direction['sign']==1 and direction['full_SHA_verified'],
                'Original16 positive raw normalization and positive existing orientation independently verified')
    for rk,dk in (('primitive_plus_response_rows','primitive_rows'),('native_plus_response_rows','native_rows')):
        p.require([r[11] for r in registry[rk]]==[r['plus_derivative'] for r in data[dk]],'Every actual new plus response')
    p.require([r[11] for r in registry['native_minus_response_rows']]==[r['minus_derivative'] for r in data['native_rows']],'Every new native minus response')
    ids=cert['selected_original_side_indices'];weights=[F(x) for x in cert['exact_nonnegative_multipliers']]
    matrix=[[(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]] for side in ids]
    responses=[sum(w*row[j] for w,row in zip(weights,matrix)) for j in range(12)]
    base=sum(w*F(data['physical_sides'][side]['current_exact_slack']) for w,side in zip(weights,ids))
    p.require(responses[:11]==[F(0)]*11 and [str(x) for x in responses]==extension['exact_weighted_slack_derivatives']
                and base==F(cert['exact_weighted_base_slack'])<0,'Independent exact original proof and new column projection')
    scales=[lcm(*(v.denominator for v in row)) for row in matrix]
    integers=[[int(v*scale) for v in row] for row,scale in zip(matrix,scales)]
    det=F(integer_det(integers),prod(scales))
    p.require((det!=0)==(extension['selected_twelve_row_rank']==12)
                and extension['old_certificate_still_annihilates_all_twelve_columns']==(responses[11]==0),
                'Independent integer Bareiss determinant and exact old-certificate status')
    face_index=registry['native_metric_order'].index('face_range_absolute_error/other_face/min')
    raw_index=registry['primitive_order'].index('raw_face/27/11');face=data['native_rows'][face_index]
    p.require(face['branch']['unique_active'] and face['branch']['active_cells']==[dict(frame=27,channel_index=11)]
                and face['branch']['abs_sign']==-1 and not face['current_passed']
                and registry['native_plus_response_rows'][face_index]==[-v for v in registry['primitive_plus_response_rows'][raw_index]]
                and registry['native_minus_response_rows'][face_index]==registry['primitive_plus_response_rows'][raw_index], 'All twelve eye-to-native minimum signed identities')
    plan=p.load('execution_plan_v1.json');rules=p.read(plan['response_numeric_binding']['path']);arms={}
    for label,passed in (('left_arm',True),('right_arm',False)):
        n=registry['native_metric_order'].index('amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/'+label)
        e=registry['primitive_order'].index('gesture_pairwise_rms_radians/'+label+'/30:40');row=data['native_rows'][n]
        p.require(row['current_passed']==passed and row['branch']['abs_sign']==1,'Original passed-left and failed-right native branches')
        for energy,native in zip(registry['primitive_plus_response_rows'][e],registry['native_plus_response_rows'][n]):
            expected=energy/(2*row['branch']['amplitude'])
            p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All twelve original arm-native chain derivatives')
        arms[label]=dict(current_native_value=row['current_E470_value'],original_native_cap=row['original_cap'],
            current_passed=passed,direction16_plus_native_error_derivative=row['plus_derivative'])
    finger=next(r for r in data['native_rows'] if r['metric']=='component_mse/gesture_pose/interior/left_fingers')
    jerk=next(r for r in data['native_rows'] if r['metric']=='component_mse/gesture_jerk/seam/right_fingers')
    mouth_key='amplitude_absolute_error/full/0:60/face_temporal_std_coefficients/mouth_jaw'
    mn=registry['native_metric_order'].index(mouth_key)
    me=registry['primitive_order'].index('face_temporal_std_coefficients/mouth_jaw/0:60')
    mouth=data['native_rows'][mn]
    p.require(mouth['current_passed'] and mouth['branch']['abs_sign']==1
                and not data['physical_sides'][98]['failed'], 'Original selected passed mouth guard98 remains passed')
    for energy,native in zip(registry['primitive_plus_response_rows'][me],registry['native_plus_response_rows'][mn]):
        expected=energy/(2*mouth['branch']['amplitude'])
        p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All twelve full-mouth native chain derivatives')
    target=next(r for r in data['native_rows'] if r['metric']=='component_mse/gesture_pose/seam/left_fingers')
    acceleration_key='component_mse/gesture_acceleration/interior/left_fingers'
    acceleration_ni=registry['native_metric_order'].index(acceleration_key)
    acceleration_pi=registry['primitive_order'].index(acceleration_key)
    acceleration=data['native_rows'][acceleration_ni]
    p.require(registry['primitive_plus_response_rows'][acceleration_pi]==registry['native_plus_response_rows'][acceleration_ni]
                and registry['native_minus_response_rows'][acceleration_ni]==[-x for x in registry['native_plus_response_rows'][acceleration_ni]],
                'All twelve selected left-finger interior acceleration native/component-MSE derivative identities')
    selected_key='amplitude_absolute_error/block/0:10/gesture_pairwise_rms_radians/right_fingers'
    selected_index=registry['native_metric_order'].index(selected_key)
    selected=data['native_rows'][selected_index]
    selected_energy_index=registry['primitive_order'].index('gesture_pairwise_rms_radians/right_fingers/0:10')
    p.require(not selected['branch']['at_abs_kink'],'Selected right-finger0:10 current amplitude branch is differentiable')
    for energy,native in zip(registry['primitive_plus_response_rows'][selected_energy_index],registry['native_plus_response_rows'][selected_index]):
        expected=selected['branch']['abs_sign']*energy/(2*selected['branch']['amplitude'])
        p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All twelve selected0:10 right-finger native chain derivatives')
    physical=p.read(plan['physical_plan_binding']['path']);model=p.read(physical['inputs']['model']['binding']['path'])
    passed_lineages=[]
    for side in (14,88,98,111,266):
        definition=model['primitive_rows'][side//2];key=definition['lineage']['native']
        ni=registry['native_metric_order'].index(key);row=data['native_rows'][ni]
        p.require(row['current_passed'] and not data['physical_sides'][side]['failed'],'All five selected original passed guards remain passed')
        if definition['family']=='amplitude_energy':
            for energy,native in zip(registry['primitive_plus_response_rows'][side//2],registry['native_plus_response_rows'][ni]):
                expected=row['branch']['abs_sign']*energy/(2*row['branch']['amplitude'])
                p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All twelve signed energy-to-native derivatives of selected passed amplitude guards')
        else:
            p.require(side==266 and definition['family']=='MSE' and definition['key']==key
                        and registry['primitive_plus_response_rows'][side//2]==registry['native_plus_response_rows'][ni]
                        and registry['native_minus_response_rows'][ni]==[-v for v in registry['native_plus_response_rows'][ni]],
                        'All twelve direct native/component-MSE signed derivative identities')
        passed_lineages.append(dict(original_side_index=side,key=definition['key'],native_metric=key,
            side='lower' if side%2 else 'upper',current_native_value=row['current_E470_value'],
            original_native_cap=row['original_cap'],current_passed=True,direction16_native_error_derivative=row['plus_derivative']))
    exits=[]
    for phase in ('GPU','CPU'):
        o=p.load(phase+'_owned_phase_outcome_v1.json')
        p.require(not o['errors'] and closed(o['owned_cleanup']),'Every original phase Job and process handle closed')
        proc=o['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.save('independent_twelve_column_extension_readback_v1.json',dict(
        status='PASS_INDEPENDENT_TWELVE_COLUMNS_EXACT_PROJECTION_INTEGER_BAREISS_DETERMINANT_AND_NATIVE_LINEAGE',
        current_existing_columns=[6,21,9,20,1,13,2,10,4,22,0,16],exact_selected_twelve_row_determinant=str(det),
        selected_twelve_rows_full_rank=det!=0,old_certificate_still_proves_twelve_column_infeasibility=responses[11]==0,
        current_direction16_exact_weighted_slack_slope=str(responses[11]),current_direction16_weighted_slack_slope=float(responses[11]),
        original_selected_passed_guard98_still_currently_passed=True,arm_native_lineages=arms,
        original_five_selected_passed_guards_still_passed=[14,88,98,111,266],passed_native_lineages=passed_lineages,
        all_ten_signed_native_derivatives_of_five_selected_passed_guards_checked=True,
        actual_direction_metric='component_mse/gesture_acceleration/interior/left_fingers',raw_normalization_sign=1,existing_orientation=1,
        selected_left_finger_interior_acceleration_native=dict(metric=acceleration_key,current_native_value=acceleration['current_E470_value'],
            original_native_cap=acceleration['original_cap'],current_passed=acceleration['current_passed'],
            direction16_native_error_derivative=acceleration['plus_derivative']),
        all_twelve_selected_acceleration_MSE_native_identities_checked=True,
        selected_right_finger0_10_native=dict(metric=selected_key,current_native_value=selected['current_E470_value'],
            original_native_cap=selected['original_cap'],current_passed=selected['current_passed'],
            direction16_native_error_derivative=selected['plus_derivative']),
        all_twelve_selected_right_finger0_10_native_chain_identities_checked=True,
        direction16_left_finger_seam_pose_error_derivative=target['plus_derivative'],
        mouth_native_lineage=dict(metric=mouth_key,current_native_value=mouth['current_E470_value'],
            original_native_cap=mouth['original_cap'],current_passed=mouth['current_passed'],
            direction16_plus_native_error_derivative=mouth['plus_derivative']),
        direction16_right_finger_seam_jerk_error_derivative=jerk['plus_derivative'],
        direction16_eye_native_error_derivative=face['plus_derivative'],
        direction16_left_finger_interior_pose_error_derivative=finger['plus_derivative'],
        all_ten_eye_native_signed_identities_checked=True,all_ten_left_and_right_arm_native_chain_identities_checked=True,
        all_ten_full_mouth_native_chain_identities_checked=True,
        original_process_exit_facts=exits,original_model_trainer_manuscript_and_inputs_preserved=True,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E506_TWELVE_COLUMN_EXTENSION',full_rank=det!=0,
        current16_weighted_slack_slope=float(responses[11]),exits=exits)))


if __name__=='__main__':main()
