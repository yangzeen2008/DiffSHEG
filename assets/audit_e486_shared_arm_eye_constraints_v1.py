"""Trace the common pair in all22 failed-side circuits to original native gates."""
from pathlib import Path
from fractions import Fraction as F
from decimal import Decimal
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import analyze_e486_five_current_column_feasibility_v1 as p


def main():
    p.c.framework_free();plan=p.read(p.NS+'/CPU_plan_v1.json');result=p.read(p.NS+'/CPU_result_v1.json')
    for b in plan['input_bindings']:p.verify(b)
    cert=p.read(result['certificate_binding']['path']);registry=p.read(plan['registry_binding']['path']);model=p.read(plan['model_binding']['path'])
    data=[p.read(b['path']) for b in plan['current_details_bindings']]
    original=p.read(plan['original_execution_plan_binding']['path']);rules=p.read(original['response_numeric_binding']['path'])
    circuits=cert['all_obstructing_six_side_certificates'];common=set.intersection(*(set(c['original_side_indices']) for c in circuits))
    p.c.require(common=={60,8627} and len(circuits)==22,'Original right-arm upper and eye lower sides shared by all22 enumerated certificates')
    arm_key='amplitude_absolute_error/block/30:40/gesture_pairwise_rms_radians/right_arm'
    eye_key='face_range_absolute_error/other_face/min'
    ai=registry['native_metric_order'].index(arm_key);ei=registry['native_metric_order'].index(eye_key)
    ar=registry['primitive_order'].index('gesture_pairwise_rms_radians/right_arm/30:40');er=registry['primitive_order'].index('raw_face/27/11')
    arm_guard=model['native173_original_direct_guards'][ai];eye_guard=model['native173_original_direct_guards'][ei]
    arm_definition=model['primitive_rows'][ar];eye_definition=model['primitive_rows'][er]
    p.c.require(2*ar==60 and 2*er+1==8627 and arm_definition['lineage']['native']==arm_key
                and F(Decimal(arm_definition['upper_exact']))==F(Decimal(arm_guard['exact_real_upper_amplitude']))**2,
                'Right-arm exact energy upper bound traces to original native amplitude cap')
    p.c.require(eye_definition['lineage']['channel_name']=='eyeLookDownRight'
                and any(r['native_parent']==eye_key for r in eye_definition['lineage']['lower_lineage']), 'Eye original lower bound traces to native face minimum')
    for j,d in enumerate(data):
        arm=d['native_rows'][ai];eye=d['native_rows'][ei]
        p.c.require(not arm['current_passed'] and not eye['current_passed']
                    and arm['original_cap']==arm_guard['original_native_cap'] and eye['original_cap']==eye_guard['original_native_cap'], 'Both are existing current native failures')
        amplitude=arm['branch']['amplitude'];energy_slope=registry['primitive_plus_response_rows'][ar][j]
        p.c.require(arm['branch']['abs_sign']==1 and arm['branch']['energy_slope']==energy_slope,'Same current positive right-arm amplitude branch')
        expected=energy_slope/(2*amplitude)
        p.c.require(abs(expected-arm['plus_derivative'])<=rules['slope_abs']+rules['slope_rel']*abs(expected), 'All five current native arm chain derivatives agree at original limits')
        p.c.require(eye['branch']['unique_active'] and eye['branch']['active_cells']==[dict(frame=27,channel_index=11)]
                    and eye['plus_derivative']==-registry['primitive_plus_response_rows'][er][j], 'All five native eye responses trace to same active coordinate')
    arm=data[-1]['native_rows'][ai];eye=data[-1]['native_rows'][ei]
    p.c.require(arm['plus_derivative']<0<eye['plus_derivative'],'Along existing positive direction01, arm error decreases while eye error increases')
    p.save('shared_right_arm_and_eye_native_lineage_readback_v1.json',dict(
        status='PASS_ALL22_CIRCUITS_SHARE_ORIGINAL_RIGHT_ARM_AND_EYE_NATIVE_GATES',certificate_binding=result['certificate_binding'],
        common_original_side_indices=[60,8627],circuits_audited=22,
        right_arm=dict(native_metric=arm_key,current_native_value=arm['current_E470_value'],original_native_cap=arm['original_cap'],
            native_excess=arm['current_E470_value']-arm['original_cap'],energy_key=arm_definition['key'],
            native_derivatives_by_current_columns_06_21_09_20_01=registry['native_plus_response_rows'][ai]),
        eye=dict(native_metric=eye_key,raw_key=eye_definition['key'],channel_name='eyeLookDownRight',
            current_native_value=eye['current_E470_value'],original_native_cap=eye['original_cap'],native_excess=eye['current_E470_value']-eye['original_cap'],
            native_derivatives_by_current_columns_06_21_09_20_01=registry['native_plus_response_rows'][ei]),
        direction01_positive_arm_native_derivative=arm['plus_derivative'],direction01_positive_eye_native_derivative=eye['plus_derivative'],
        evidence_is_local_signed_response_not_finite_quality_improvement=True,
        pair_shared_only_by_enumerated_failed_side_certificates_not_proven_unique_global_obstruction=True,
        no_guard_relaxed_or_removed=True,new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_SHARED_RIGHT_ARM_AND_EYE_NATIVE_LINEAGE',arm_excess=arm['current_E470_value']-arm['original_cap'],
        eye_excess=eye['current_E470_value']-eye['original_cap'],direction01_arm_derivative=arm['plus_derivative'],direction01_eye_derivative=eye['plus_derivative'])))


if __name__=='__main__':main()
