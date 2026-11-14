"""Admit one measured sixth column and audit all existing22 proof extensions.

No parameter coefficients, optimizer, finite candidate or feasibility claim.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import copy,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e488_same_point_direction13_v1 as p
from assets.finalize_e431_screen23_v1 import closed
OLD='logs/e485_same_point_direction01_20261020'
PROOF='logs/e486_five_current_column_feasibility_20261020'


def verify(b):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen actual current input '+b['path'])


def main():
    p.c.framework_free();scope=p.read(PROOF+'/next_CPU_existing_direction_preparation_scope_v1.json')
    for key in ('certificate_binding','selection_binding','current_five_column_registry_binding'):verify(scope[key])
    previous=p.read(scope['current_five_column_registry_binding']['path']);cert=p.read(scope['certificate_binding']['path'])
    current=p.load('independent_actual_current_point_response_readback_v1.json')
    p.require(current['current_direction_admitted'] and not current['actual_point_passed'], 'Actual13 admitted only after complete current review')
    cpu=p.load('CPU_review_v1.json');gpu=p.load('GPU_worker_result_v1.json');old_gpu=p.read(OLD+'/GPU_worker_result_v1.json')
    inputs=[scope['certificate_binding'],scope['current_five_column_registry_binding']]
    for key,obj in (('details_binding',cpu),('construction_binding',gpu),('direction_binding',gpu),('construction_binding',old_gpu)):
        verify(obj[key]);inputs.append(obj[key])
    p.require(p.read(gpu['construction_binding']['path'])==p.read(old_gpu['construction_binding']['path'])
              and gpu['temporary_point_hash']==old_gpu['temporary_point_hash']==previous['point']['temporary_point_hash'], 'Same exact E470 parameter point across all six columns')
    direction=p.read(gpu['direction_binding']['path'])
    p.require(direction['existing_direction_index']==13 and direction['sign']==1 and direction['raw_normalization_sign']==1
              and direction['full_SHA_verified'] and gpu['source_probe_restored'], 'Original raw sign and existing positive orientation')
    for phase in ('GPU','CPU'):
        o=p.load(phase+'_owned_phase_outcome_v1.json');p.require(not o['errors'] and closed(o['owned_cleanup']),'Original13 phase closed')
    details=p.read(cpu['details_binding']['path']);old_cpu=p.read(OLD+'/CPU_review_v1.json');verify(old_cpu['details_binding']);old=p.read(old_cpu['details_binding']['path'])
    table=p.read(OLD+'/all173_current_columns06_21_09_20_01_v1.json')['rows']
    native=[];nplus=[];nminus=[];primitive_plus=[];failed=[]
    for i,(row,prior,t) in enumerate(zip(details['native_rows'],old['native_rows'],table)):
        p.require(all(row[k]==prior[k] for k in ('metric','current_E470_value','original_cap','current_passed')), 'Same173 native bases and original caps')
        for r in (row,prior):
            p.require({k:v for k,v in r['branch'].items() if k!='energy_slope'}=={k:v for k,v in prior['branch'].items() if k!='energy_slope'},'Same primal branch metadata')
        plus=previous['native_plus_response_rows'][i]+[row['plus_derivative']]
        minus=previous['native_minus_response_rows'][i]+[row['minus_derivative']]
        nplus.append(plus);nminus.append(minus)
        native.append(dict(metric=row['metric'],current_value=row['current_E470_value'],original_cap=row['original_cap'],current_passed=row['current_passed'],
            plus_by_existing_indices_06_21_09_20_01_13=plus,minus_by_existing_indices_06_21_09_20_01_13=minus,
            old_E346_direction13_plus=row['old_E346_plus'],current13_minus_old=row['current_minus_old'],
            branches_by_existing_indices_06_21_09_20_01_13=t['branches_by_existing_indices_06_21_09_20_01']+[row['branch']]))
    for i,(row,prior) in enumerate(zip(details['primitive_rows'],old['primitive_rows'])):
        p.require(all(row[k]==prior[k] for k in ('index','key','value')) and previous['primitive_order'][i]==row['key'],'All5985 current primitive identities/base')
        primitive_plus.append(previous['primitive_plus_response_rows'][i]+[row['plus_derivative']])
    for row,prior in zip(details['physical_sides'],old['physical_sides']):
        p.require(all(row[k]==prior[k] for k in ('original_side_index','key','current_exact_slack','failed')),'All11970 original physical decisions')
        if row['failed']:
            side=row['original_side_index'];sign=1 if side%2 else -1
            slopes=[sign*F(x) for x in primitive_plus[side//2]]
            failed.append(dict(original_side_index=side,key=row['key'],current_exact_slack=row['current_exact_slack'],
                plus_slack_by_existing_indices_06_21_09_20_01_13=[float(x) for x in slopes]))
    p.require(details['OR_groups']==old['OR_groups'],'All seven OR groups unchanged')
    for row,prior in zip(details['OR_alternatives'],old['OR_alternatives']):
        p.require(all(row[k]==prior[k] for k in ('primitive_index','metric','exact_slack','satisfied')),'All13680 OR base decisions')
    p.require(len(native)==173 and len(primitive_plus)==5985 and len(failed)==11,'Complete six-current-column coverage')
    point=copy.deepcopy(previous['point']);point.update(existing_direction_indices=[6,21,9,20,1,13],current_column_count=6,
        remaining17_old_columns_are_not_current_columns=True)
    point.pop('remaining18_old_columns_are_not_current_columns',None)
    rb=p.save('admitted_same_E470_current_columns06_21_09_20_01_13_v1.json',dict(
        status='SIX_ACTUAL_SAME_POINT_CURRENT_COLUMNS_NO_MIXED_ANCHOR_MATRIX',point=point,input_bindings=inputs,
        native_metric_order=previous['native_metric_order'],native_plus_response_rows=nplus,native_minus_response_rows=nminus,
        primitive_order=previous['primitive_order'],primitive_plus_response_rows=primitive_plus,
        new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    nb=p.save('all173_current_columns06_21_09_20_01_13_v1.json',dict(point=point,rows=native))
    fb=p.save('all11_failed_sides_current_columns06_21_09_20_01_13_v1.json',dict(point=point,rows=failed))
    proof_rows=[]
    for proof in cert['all_obstructing_six_side_certificates']:
        ids=proof['original_side_indices'];w=[F(x) for x in proof['exact_nonnegative_multipliers']]
        g=[];base=F(0)
        for k,side in enumerate(ids):
            row=details['physical_sides'][side];sign=1 if side%2 else -1
            g.append([sign*F(x) for x in primitive_plus[side//2]]);base+=w[k]*F(row['current_exact_slack'])
        responses=[sum(w[i]*g[i][j] for i in range(6)) for j in range(6)]
        p.require(responses[:5]==[F(0)]*5 and base==F(proof['exact_weighted_base_slack'])<0, 'All22 original current five-column proofs preserved')
        proof_rows.append(dict(original_side_indices=ids,exact_weighted_slack_derivatives=[str(x) for x in responses],
            current13_weighted_slack_slope=float(responses[5]),old_certificate_still_annihilates_all_six_columns=responses[5]==0,
            exact_weighted_base_slack=str(base)))
    chosen=proof_rows[0];ids=chosen['original_side_indices'];matrix=[]
    for side in ids:
        matrix.append([(1 if side%2 else -1)*F(x) for x in primitive_plus[side//2]])
    determinant=F(0)
    for perm in permutations(range(6)):
        term=F(-1 if sum(perm[i]>perm[j] for i in range(6) for j in range(i+1,6))%2 else 1)
        for i,j in enumerate(perm):term*=matrix[i][j]
        determinant+=term
    selection=p.read(scope['selection_binding']['path']);old_projection=selection['selected_old_projection']['old_anchor_weighted_slack_slope']
    surviving=sum(row['old_certificate_still_annihilates_all_six_columns'] for row in proof_rows)
    eb=p.save('all22_five_column_certificates_direction13_extension_v1.json',dict(
        status='EXACT_EXISTING22_CERTIFICATE_EXTENSIONS_NO_NEW_FEASIBILITY_SOLVE',certificate_binding=scope['certificate_binding'],registry_binding=rb,
        original_side_indices=ids,all22_existing_certificate_extensions=proof_rows,selected_certificate_extension=chosen,
        selected_six_row_six_column_determinant_exact=str(determinant),selected_six_rows_rank6=determinant!=0,
        prior22_certificates_still_prove_six_column_infeasibility=surviving,
        selected_old_anchor_direction13_weighted_slack_slope=old_projection,
        selected_current_direction13_weighted_slack_slope=chosen['current13_weighted_slack_slope'],
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        full23_current_response_available=False,parameter_VJP_adjoint_consistency_measured=False,
        no_correction_coefficients_or_step_selected=True,new_solver_calls=0,optimizer_updates=0))
    result=dict(status='COMPLETE_SIX_CURRENT_COLUMNS_AND_ALL22_OLD_PROOF_EXTENSIONS',registry_binding=rb,native_comparison_binding=nb,
        failed_side_comparison_binding=fb,certificate_extension_binding=eb,current_existing_direction_indices=[6,21,9,20,1,13],
        selected_six_rows_rank6=determinant!=0,current13_weighted_slack_slope=chosen['current13_weighted_slack_slope'],
        prior22_certificates_still_prove_six_column_infeasibility=surviving,
        same_point_quality='163/173_UNCHANGED_REJECTED',new_parameter_points=0,new_solver_calls=0,optimizer_updates=0)
    p.save('six_current_columns_comparison_result_v1.json',result);print(json.dumps(result))


if __name__=='__main__':main()
