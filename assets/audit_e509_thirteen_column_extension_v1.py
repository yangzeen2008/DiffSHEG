"""Independent exact proof extension and original native lineages for current13."""
from pathlib import Path
from fractions import Fraction as F
from math import lcm, prod
import json, sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e509_same_point_direction03_v1 as p
from assets.audit_e273_single_real_field_precision_v1 import not_live
from assets.finalize_e431_screen23_v1 import closed


def integer_det(rows):
    a=[r[:] for r in rows];n=len(a);previous=1;sign=1
    for k in range(n-1):
        pivot=next((i for i in range(k,n) if a[i][k]),None)
        if pivot is None:return 0
        if pivot!=k:a[k],a[pivot]=a[pivot],a[k];sign=-sign
        diagonal=a[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                numerator=a[i][j]*diagonal-a[i][k]*a[k][j]
                p.require(numerator%previous==0,'Independent Bareiss division exactly integral')
                a[i][j]=numerator//previous
            a[i][k]=0
        previous=diagonal
    return sign*a[-1][-1]


def bound(b):
    p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen independent current13 input '+b['path'])


def main():
    p.c.framework_free()
    result=p.load('thirteen_current_columns_comparison_result_v1.json')
    for k,b in result.items():
        if k.endswith('_binding'):bound(b)
    registry=p.read(result['registry_binding']['path'])
    extension=p.read(result['certificate_extension_binding']['path'])
    bound(extension['certificate_binding']);cert=p.read(extension['certificate_binding']['path'])
    scope=p.read('logs/e507_twelve_current_column_feasibility_20261020/next_CPU_existing_direction_preparation_scope_v1.json')
    bound(scope['current_twelve_column_registry_binding'])
    prior=p.read(scope['current_twelve_column_registry_binding']['path'])
    indices=[6,21,9,20,1,13,2,10,4,22,0,16,3]
    p.require(registry['point']['existing_direction_indices']==indices
              and registry['point']['current_column_count']==13,'Thirteen actual current indices')
    for k in ('native_plus_response_rows','native_minus_response_rows','primitive_plus_response_rows'):
        p.require(all(len(r)==13 for r in registry[k]) and [r[:12] for r in registry[k]]==prior[k],
                  'Every previous twelve-column entry unchanged')
    cpu=p.load('CPU_review_v1.json');bound(cpu['details_binding']);data=p.read(cpu['details_binding']['path'])
    gpu=p.load('GPU_worker_result_v1.json');bound(gpu['direction_binding']);direction=p.read(gpu['direction_binding']['path'])
    p.require(direction['existing_direction_index']==3 and direction['raw_normalization_sign']==1
              and direction['sign']==1 and direction['full_SHA_verified'],'Existing3 sign and complete original gradient verified')
    for rk,dk in (('primitive_plus_response_rows','primitive_rows'),('native_plus_response_rows','native_rows')):
        p.require([r[12] for r in registry[rk]]==[r['plus_derivative'] for r in data[dk]],'Every new plus response independently read back')
    p.require([r[12] for r in registry['native_minus_response_rows']]==[r['minus_derivative'] for r in data['native_rows']],
              'Every new native minus response read back')
    ids=cert['selected_original_side_indices'];weights=[F(x) for x in cert['exact_nonnegative_multipliers']]
    p.require(len(ids)==len(weights)==13 and all(w>0 for w in weights) and sum(weights)==1,'Original thirteen-side positive certificate')
    matrix=[[(1 if side%2 else -1)*F(v) for v in registry['primitive_plus_response_rows'][side//2]] for side in ids]
    responses=[sum(w*row[j] for w,row in zip(weights,matrix)) for j in range(13)]
    base=sum(w*F(data['physical_sides'][side]['current_exact_slack']) for w,side in zip(weights,ids))
    p.require(responses[:12]==[F(0)]*12 and [str(x) for x in responses]==extension['exact_weighted_slack_derivatives']
              and base==F(cert['exact_weighted_base_slack'])<0,'Independent exact old proof and new projection')
    scales=[lcm(*(v.denominator for v in row)) for row in matrix]
    integers=[[int(v*scale) for v in row] for row,scale in zip(matrix,scales)]
    determinant=F(integer_det(integers),prod(scales))
    p.require((determinant!=0)==(extension['selected_thirteen_row_rank']==13)
              and extension['old_certificate_still_annihilates_all_thirteen_columns']==(responses[12]==0),
              'Independent integer determinant and exact old-proof status')
    plan=p.load('execution_plan_v1.json');rules=p.read(plan['response_numeric_binding']['path'])
    physical=p.read(plan['physical_plan_binding']['path']);model=p.read(physical['inputs']['model']['binding']['path'])
    lineages=[]
    for side in (14,29,72,98,111,156):
        definition=model['primitive_rows'][side//2];key=definition['lineage']['native']
        ni=registry['native_metric_order'].index(key);row=data['native_rows'][ni]
        p.require(row['current_passed'] and not data['physical_sides'][side]['failed'],
                  'Each of six original passed guards remains passed at unchanged point')
        if definition['family']=='amplitude_energy':
            p.require(not row['branch']['at_abs_kink'],'Selected passed native amplitude branch differentiable')
            for energy,native in zip(registry['primitive_plus_response_rows'][side//2],registry['native_plus_response_rows'][ni]):
                expected=row['branch']['abs_sign']*energy/(2*row['branch']['amplitude'])
                p.require(abs(expected-native)<=rules['slope_abs']+rules['slope_rel']*abs(expected),
                          'All thirteen energy-to-native chain derivatives within unchanged original tolerance')
        else:
            p.require(side==156 and definition['family']=='MSE'
                      and key=='component_mse/face_reconstruction/interior/mouth_jaw'
                      and definition['key']==key
                      and registry['primitive_plus_response_rows'][side//2]==registry['native_plus_response_rows'][ni]
                      and registry['native_minus_response_rows'][ni]==[-v for v in registry['native_plus_response_rows'][ni]],
                      'All thirteen direct mouth interior reconstruction MSE identities')
        lineages.append(dict(original_side_index=side,native_metric=key,key=definition['key'],
            side='lower' if side%2 else 'upper',current_native_value=row['current_E470_value'],
            original_native_cap=row['original_cap'],current_passed=True,direction03_native_error_derivative=row['plus_derivative']))
    target_key='component_mse/face_reconstruction/seam/mouth_jaw'
    ni=registry['native_metric_order'].index(target_key);pi=registry['primitive_order'].index(target_key)
    target=data['native_rows'][ni]
    p.require(registry['primitive_plus_response_rows'][pi]==registry['native_plus_response_rows'][ni]
              and registry['native_minus_response_rows'][ni]==[-v for v in registry['native_plus_response_rows'][ni]],
              'All thirteen selected mouth seam reconstruction MSE identities')
    face_ni=registry['native_metric_order'].index('face_range_absolute_error/other_face/min')
    face_pi=registry['primitive_order'].index('raw_face/27/11');face=data['native_rows'][face_ni]
    p.require(face['branch']['unique_active'] and face['branch']['active_cells']==[dict(frame=27,channel_index=11)]
              and face['branch']['abs_sign']==-1 and not face['current_passed']
              and registry['native_plus_response_rows'][face_ni]==[-v for v in registry['primitive_plus_response_rows'][face_pi]]
              and registry['native_minus_response_rows'][face_ni]==registry['primitive_plus_response_rows'][face_pi],
              'All thirteen eye native minimum signed identities')
    exits=[]
    for phase in ('GPU','CPU'):
        out=p.load(phase+'_owned_phase_outcome_v1.json')
        p.require(not out['errors'] and closed(out['owned_cleanup']),'Every native phase process Job and physical handle closed')
        proc=out['owned_cleanup']['popen_close']['original_process']
        exits.append(not_live(dict(pid=proc['pid'],native_birth_100ns=proc['native_create_time_100ns'])))
    for row in plan['sources']+plan['protected']+plan['small_inputs']:p.verify(row)
    p.save('independent_thirteen_column_extension_readback_v1.json',dict(
        status='PASS_INDEPENDENT_THIRTEEN_COLUMNS_EXACT_PROJECTION_INTEGER_DETERMINANT_AND_SIX_NATIVE_LINEAGES',
        current_existing_columns=indices,exact_selected_thirteen_row_determinant=str(determinant),
        selected_thirteen_rows_full_rank=determinant!=0,
        old_certificate_still_proves_thirteen_column_infeasibility=responses[12]==0,
        current_direction03_exact_weighted_slack_slope=str(responses[12]),
        current_direction03_weighted_slack_slope=float(responses[12]),
        original_six_selected_passed_guards_still_passed=[14,29,72,98,111,156],passed_native_lineages=lineages,
        all_thirteen_five_amplitude_and_one_interior_reconstruction_native_identities_checked=True,
        actual_direction_metric=target_key,raw_normalization_sign=1,existing_orientation=1,
        selected_mouth_seam_reconstruction_native=dict(metric=target_key,current_native_value=target['current_E470_value'],
            original_native_cap=target['original_cap'],current_passed=target['current_passed'],
            direction03_native_error_derivative=target['plus_derivative']),
        all_thirteen_selected_seam_reconstruction_MSE_identities_checked=True,
        all_thirteen_eye_native_signed_identities_checked=True,direction03_eye_native_error_derivative=face['plus_derivative'],
        original_process_exit_facts=exits,original_model_trainer_manuscript_and_inputs_preserved=True,
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        new_GPU_calls=0,new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    print(json.dumps(dict(status='PASS_INDEPENDENT_E509_THIRTEEN_COLUMN_EXTENSION',full_rank=determinant!=0,
        current03_weighted_slack_slope=float(responses[12]),exits=exits)))


if __name__=='__main__':main()
