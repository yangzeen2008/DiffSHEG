"""Independent exact registry projections and elimination rank, no model/solver."""
from pathlib import Path
from fractions import Fraction as F
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e488_same_point_direction13_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed


def main():
    p.c.framework_free();result=p.load('six_current_columns_comparison_result_v1.json')
    for key,b in result.items():
        if key.endswith('_binding'):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen six-column comparison')
    registry=p.read(result['registry_binding']['path']);extension=p.read(result['certificate_extension_binding']['path'])
    original=p.read(extension['certificate_binding']['path']);prior=p.read('logs/e485_same_point_direction01_20261020/admitted_same_E470_current_columns06_21_09_20_01_v1.json')
    for key in ('native_plus_response_rows','native_minus_response_rows','primitive_plus_response_rows'):
        p.require([row[:5] for row in registry[key]]==prior[key],'All prior five current entries exactly preserved')
    details=p.load('CPU_review_v1.json');data=p.read(details['details_binding']['path'])
    p.require([row[5] for row in registry['primitive_plus_response_rows']]==[r['plus_derivative'] for r in data['primitive_rows']]
              and [row[5] for row in registry['native_plus_response_rows']]==[r['plus_derivative'] for r in data['native_rows']]
              and [row[5] for row in registry['native_minus_response_rows']]==[r['minus_derivative'] for r in data['native_rows']], 'All actual new column values read back')
    face_index=registry['native_metric_order'].index('face_range_absolute_error/other_face/min')
    raw_index=registry['primitive_order'].index('raw_face/27/11')
    face=data['native_rows'][face_index]
    p.require(face['branch']['unique_active'] and face['branch']['active_cells']==[dict(frame=27,channel_index=11)]
              and face['branch']['abs_sign']==-1 and not face['current_passed']
              and registry['native_plus_response_rows'][face_index]==[-v for v in registry['primitive_plus_response_rows'][raw_index]]
              and registry['native_minus_response_rows'][face_index]==registry['primitive_plus_response_rows'][raw_index],
              'All six signed native face minimum responses trace to the unchanged active eye coordinate')
    arm_index=registry['native_metric_order'].index('amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/right_arm')
    energy_index=registry['primitive_order'].index('gesture_pairwise_rms_radians/right_arm/30:40')
    arm=data['native_rows'][arm_index];plan=p.load('execution_plan_v1.json');rules=p.read(plan['response_numeric_binding']['path'])
    p.require(arm['branch']['abs_sign']==1 and not arm['current_passed'],'Same current failed right-arm native amplitude branch')
    for value,native in zip(registry['primitive_plus_response_rows'][energy_index],registry['native_plus_response_rows'][arm_index]):
        expected=value/(2*arm['branch']['amplitude'])
        p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),'All six right-arm original native chain derivatives independently checked')
    surviving=0;matrix=None
    for i,(proof,row) in enumerate(zip(original['all_obstructing_six_side_certificates'],extension['all22_existing_certificate_extensions'])):
        ids=proof['original_side_indices'];w=[F(x) for x in proof['exact_nonnegative_multipliers']]
        g=[[(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]] for side in ids]
        projected=[sum(w[k]*g[k][j] for k in range(6)) for j in range(6)]
        p.require(ids==row['original_side_indices'] and [str(x) for x in projected]==row['exact_weighted_slack_derivatives']
                  and projected[:5]==[F(0)]*5,'Independent all22 registry-projected sixth-column responses')
        surviving+=projected[5]==0
        if i==0:matrix=[r[:] for r in g]
    p.require(len(extension['all22_existing_certificate_extensions'])==22 and surviving==extension['prior22_certificates_still_prove_six_column_infeasibility'],'All22 existing certificate statuses')
    rank=0;det=F(1)
    for col in range(6):
        pivot=next((i for i in range(rank,6) if matrix[i][col]),None)
        if pivot is None:continue
        if pivot!=rank:matrix[rank],matrix[pivot]=matrix[pivot],matrix[rank];det=-det
        value=matrix[rank][col];det*=value
        for i in range(rank+1,6):
            ratio=matrix[i][col]/value
            matrix[i]=[x-ratio*y for x,y in zip(matrix[i],matrix[rank])]
        rank+=1
    if rank<6:det=F(0)
    p.require(F(extension['selected_six_row_six_column_determinant_exact'])==det
              and extension['selected_six_rows_rank6']==(rank==6),'Exact elimination determinant independently agrees with720-term expansion')
    exits=[]
    for phase in ('GPU','CPU'):
        outcome=p.load(phase+'_owned_phase_outcome_v1.json');p.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Original phase native resources closed')
        proc=outcome['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    plan=p.load('execution_plan_v1.json')
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.save('independent_six_column_extensions_readback_v1.json',dict(
        status='PASS_ALL22_INDEPENDENT_PROJECTIONS_ELIMINATION_RANK_AND_NATIVE_EXITS',
        current_existing_columns=[6,21,9,20,1,13],selected_six_row_rank=rank,
        active_eye_raw_coordinate='raw_face/27/11',current_direction13_eye_raw_derivative=data['primitive_rows'][raw_index]['plus_derivative'],
        current_direction13_native_face_min_derivative=face['plus_derivative'],all_six_eye_native_signed_response_identities_checked=True,
        current_direction13_native_right_arm_amplitude_derivative=arm['plus_derivative'],all_six_right_arm_native_chain_identities_checked=True,
        prior22_certificates_still_prove_six_column_infeasibility=surviving,
        original_process_exit_facts=exits,original_model_trainer_manuscript_and_inputs_preserved=True,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E488_SIX_COLUMN_READBACK',selected_six_row_rank=rank,
        surviving_old_certificates=surviving,exits=exits)))


if __name__=='__main__':main()
