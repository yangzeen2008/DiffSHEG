"""Join three measured same-point columns and read the old certificate extension.

No linear solve, correction coefficients, new parameter point or model invocation.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e479_same_point_direction09_v1 as p
from assets.finalize_e431_screen23_v1 import closed
NAMESPACES=('logs/e475_same_point_direction06_20261020','logs/e477_same_point_direction21_20261020',p.NS)
INDICES=(6,21,9)


def verify(b):p.require(p.c.snapshot(b['path'])['binding']==b,'Frozen measured input '+b['path'])


def minor(a,b):return a[0]*b[1]-a[1]*b[0]


def main():
    p.c.framework_free();data=[];inputs=[];construct=[];hashes=[]
    scope=p.read('logs/e477_same_point_direction21_20261020/next_CPU_selected_existing_direction_scope_v1.json')
    for key in ('certificate_binding','selection_binding','current_two_column_registry_binding'):
        verify(scope[key]);inputs.append(scope[key])
    for ns,index in zip(NAMESPACES,INDICES):
        admission=p.read(ns+'/independent_actual_current_point_response_readback_v1.json')
        p.require(admission['current_direction_admitted'] and not admission['actual_point_passed'],'All columns independently admitted; fixed point rejected')
        inputs.append(p.c.snapshot(ns+'/independent_actual_current_point_response_readback_v1.json')['binding'])
        cpu=p.read(ns+'/CPU_review_v1.json');gpu=p.read(ns+'/GPU_worker_result_v1.json')
        for key,obj in (('details_binding',cpu),('construction_binding',gpu),('direction_binding',gpu)):
            verify(obj[key]);inputs.append(obj[key])
        direction=p.read(gpu['direction_binding']['path'])
        p.require(direction['existing_direction_index']==index and direction['sign']==1
                  and direction['full_SHA_verified'] and gpu['source_probe_restored'], 'Measured existing positive orientation')
        for phase in ('GPU','CPU'):
            outcome=p.read(ns+'/'+phase+'_owned_phase_outcome_v1.json')
            p.require(not outcome['errors'] and closed(outcome['owned_cleanup']),'Measured phase resources closed')
        data.append(p.read(cpu['details_binding']['path']))
        construct.append(p.read(gpu['construction_binding']['path']));hashes.append(gpu['temporary_point_hash'])
    p.require(construct[0]==construct[1]==construct[2] and hashes[0]==hashes[1]==hashes[2], 'All three exact same E470 parameter bytes')
    native=[];nplus=[];nminus=[];primitives=[];plus=[];failed=[]
    for rows in zip(*(d['native_rows'] for d in data)):
        first=rows[0]
        for row in rows[1:]:
            p.require(all(row[k]==first[k] for k in ('metric','current_E470_value','original_cap','current_passed')), 'Same native values and original limits')
            # Amplitude branch records also contain energy_slope, which is
            # intentionally different for each measured parameter direction.
            primal_branch=lambda r:{k:v for k,v in r['branch'].items() if k!='energy_slope'}
            p.require(primal_branch(row)==primal_branch(first),'All primal branch metadata identical; retain each directional energy slope')
        nplus.append([r['plus_derivative'] for r in rows]);nminus.append([r['minus_derivative'] for r in rows])
        native.append(dict(metric=first['metric'],current_value=first['current_E470_value'],original_cap=first['original_cap'],
            current_passed=first['current_passed'],plus_by_existing_indices_06_21_09=nplus[-1],minus_by_existing_indices_06_21_09=nminus[-1],
            old_E346_direction09_plus=rows[2]['old_E346_plus'],current09_minus_old=rows[2]['current_minus_old'],
            branches_by_existing_indices_06_21_09=[r['branch'] for r in rows]))
    for rows in zip(*(d['primitive_rows'] for d in data)):
        first=rows[0]
        p.require(all(all(r[k]==first[k] for k in ('index','key','value')) for r in rows[1:]),'Same primitive identity/base')
        plus.append([r['plus_derivative'] for r in rows]);primitives.append(first['key'])
    for rows in zip(*(d['physical_sides'] for d in data)):
        first=rows[0]
        p.require(all(all(r[k]==first[k] for k in ('original_side_index','key','current_exact_slack','failed')) for r in rows[1:]),'Same all original physical decisions')
        if first['failed']:
            failed.append(dict(original_side_index=first['original_side_index'],key=first['key'],current_exact_slack=first['current_exact_slack'],
                plus_slack_by_existing_indices_06_21_09=[r['plus_slack_derivative'] for r in rows]))
    p.require(data[0]['OR_groups']==data[1]['OR_groups']==data[2]['OR_groups'], 'All original existential groups unchanged')
    for rows in zip(*(d['OR_alternatives'] for d in data)):
        p.require(all(all(r[k]==rows[0][k] for k in ('primitive_index','metric','exact_slack','satisfied')) for r in rows[1:]),'All original13680 OR bases unchanged')
    p.require(len(native)==173 and len(primitives)==5985 and len(failed)==11,'Complete measured coverage')
    previous=p.read(scope['current_two_column_registry_binding']['path'])
    p.require([r[:2] for r in nplus]==previous['native_plus_response_rows']
              and [r[:2] for r in nminus]==previous['native_minus_response_rows']
              and [r[:2] for r in plus]==previous['primitive_plus_response_rows'], 'Previous actual two-column registry exactly preserved')
    point=dict(existing_direction_indices=list(INDICES),current_column_count=3,original_direction_count=23,
        remaining20_old_columns_are_not_current_columns=True,full23_current_response_available=False,
        temporary_point_hash=hashes[0],candidate_parameter_named_digest=construct[0]['candidate_parameter_named_digest'],
        parameter_VJP_adjoint_consistency_measured=False)
    registry=p.save('admitted_same_E470_current_columns06_21_09_v1.json',dict(status='THREE_ACTUAL_SAME_POINT_CURRENT_COLUMNS_NO_MIXED_ANCHOR_MATRIX',
        point=point,input_bindings=inputs,native_metric_order=[r['metric'] for r in native],native_plus_response_rows=nplus,
        native_minus_response_rows=nminus,primitive_order=primitives,primitive_plus_response_rows=plus,
        new_parameter_points=0,new_solver_calls=0,optimizer_updates=0))
    nb=p.save('all173_current_columns06_21_09_v1.json',dict(point=point,rows=native))
    fb=p.save('all11_failed_sides_current_columns06_21_09_v1.json',dict(point=point,rows=failed))
    cert=p.read(scope['certificate_binding']['path']);weights=[F(x) for x in cert['exact_nonnegative_multipliers']]
    selected=[];g=[];slacks=[]
    for witness in cert['rows']:
        row=next(r for r in failed if r['original_side_index']==witness['original_side_index'])
        slopes=[F(x) for x in row['plus_slack_by_existing_indices_06_21_09']]
        p.require(slopes[:2]==[F(witness['direction06_plus_slack']),F(witness['direction21_plus_slack'])]
                  and row['current_exact_slack']==witness['exact_current_slack'], 'Same exact old obstruction rows')
        g.append(slopes);slacks.append(F(row['current_exact_slack']));selected.append(row)
    residuals=[sum(weights[i]*g[i][j] for i in range(3)) for j in range(3)]
    base=sum(weights[i]*slacks[i] for i in range(3))
    raw=[minor(g[1],g[2]),minor(g[2],g[0]),minor(g[0],g[1])]
    determinant=sum(raw[i]*g[i][2] for i in range(3))
    p.require(residuals[:2]==[F(0),F(0)] and base==F(cert['exact_weighted_base_slack'])
              and determinant==sum(raw)*residuals[2], 'Exact extension residual and determinant identity')
    selection=p.read(scope['selection_binding']['path'])
    old_projection=F(selection['selected_old_projection']['old_E346_weighted_slack_slope_exact'])
    extension=p.save('old_two_column_certificate_direction09_extension_v1.json',dict(
        status='EXACT_OLD_CERTIFICATE_EXTENSION_READBACK_NO_FEASIBILITY_SOLVE',certificate_binding=scope['certificate_binding'],registry_binding=registry,
        rows=selected,exact_nonnegative_proof_multipliers=[str(w) for w in weights],
        exact_weighted_slack_derivatives=[str(r) for r in residuals],weighted_slack_derivatives=[float(r) for r in residuals],
        exact_weighted_base_slack=str(base),weighted_base_slack_float=float(base),
        exact_three_row_three_column_determinant=str(determinant),determinant_float=float(determinant),
        selected_three_rows_rank3_in_stored_affine_model=determinant!=0,
        original_two_column_certificate_still_annihilates_three_columns=residuals[2]==0,
        old_anchor_direction09_weighted_slack_slope=float(old_projection),current_direction09_weighted_slack_slope=float(residuals[2]),
        current_minus_old_projection=float(residuals[2]-old_projection),
        all_original_guards_joint_feasibility_evaluated=False,finite_step_safety_evaluated=False,
        global_nonlinear_feasibility_claim=False,proof_multipliers_are_not_training_weights_or_correction_coefficients=True,
        parameter_VJP_adjoint_consistency_measured=False,new_solver_calls=0,optimizer_updates=0))
    result=dict(status='COMPLETE_THREE_CURRENT_COLUMNS_AND_OLD_CERTIFICATE_EXTENSION',registry_binding=registry,native_comparison_binding=nb,
        failed_side_comparison_binding=fb,certificate_extension_binding=extension,current_existing_direction_indices=list(INDICES),
        selected_three_rows_rank3=determinant!=0,current09_weighted_slack_slope=float(residuals[2]),
        same_point_quality='163/173_UNCHANGED_REJECTED',new_parameter_points=0,new_solver_calls=0,optimizer_updates=0)
    p.save('three_current_columns_comparison_result_v1.json',result);print(json.dumps(result))


if __name__=='__main__':main()
