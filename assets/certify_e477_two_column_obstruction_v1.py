"""Exact three-side obstruction for two observed current columns; no optimizer.

Multipliers are a read-only proof, never loss weights or parameter coefficients.
The result concerns the stored affine derivative model, not finite network steps.
"""
from pathlib import Path
from fractions import Fraction as F
import json,math,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from assets import execute_e477_same_point_direction21_v1 as p
from assets.finalize_e400_composite_output_v1 import arrays
SIDE_INDICES=(19,262,228)


def det(a,b):return a[0]*b[1]-a[1]*b[0]


def mul(a,b):
    values=[x*y for x in a for y in b]
    return min(values),max(values)


def determinant_interval(a,b):
    first=mul(a[0],b[1]);second=mul(a[1],b[0])
    return first[0]-second[1],first[1]-second[0]


def main():
    p.c.framework_free()
    namespaces=['logs/e475_same_point_direction06_20261020',p.NS];data=[];bindings=[]
    for ns in namespaces:
        admitted=p.read(ns+'/independent_actual_current_point_response_readback_v1.json')
        p.require(admitted['current_direction_admitted'],'Both observed current columns independently admitted')
        review=p.read(ns+'/CPU_review_v1.json');b=review['details_binding']
        p.require(p.c.snapshot(b['path'])['binding']==b,'Actual current full response binding');bindings.append(b)
        data.append(p.read(b['path']))
    g=[];slacks=[];rows=[];intervals=[]
    plan=p.load('execution_plan_v1.json');rules=p.read(plan['response_numeric_binding']['path'])
    for side_index in SIDE_INDICES:
        a,b=(x['physical_sides'][side_index] for x in data)
        p.require(a['key']==b['key'] and a['current_exact_slack']==b['current_exact_slack']
                  and F(a['current_exact_slack'])<0,'All three original sides currently failed at the same point')
        slopes=[F(a['plus_slack_derivative']),F(b['plus_slack_derivative'])]
        g.append(slopes);slacks.append(F(a['current_exact_slack']))
        row_intervals=[]
        for k in (0,1):
            independent=F(data[k]['primitive_rows'][side_index//2]['independent_plus'])
            allowance=F(rules['slope_abs'])+F(rules['slope_rel'])*abs(independent)
            row_intervals.append((slopes[k]-allowance,slopes[k]+allowance))
        intervals.append(row_intervals)
        rows.append(dict(original_side_index=side_index,key=a['key'],exact_current_slack=a['current_exact_slack'],
                         direction06_plus_slack=str(slopes[0]),direction21_plus_slack=str(slopes[1])))
    raw=[det(g[1],g[2]),det(g[2],g[0]),det(g[0],g[1])]
    p.require(all(x>0 for x in raw),'All exact cyclic-minor multipliers positive')
    weights=[x/sum(raw) for x in raw]
    residuals=[sum(weights[i]*g[i][j] for i in range(3)) for j in range(2)]
    rhs=sum(weights[i]*slacks[i] for i in range(3))
    p.require(residuals==[F(0),F(0)] and rhs<0,'Exact nonnegative annihilator and strictly negative base slack')
    det_boxes=[determinant_interval(intervals[1],intervals[2]),determinant_interval(intervals[2],intervals[0]),determinant_interval(intervals[0],intervals[1])]
    p.require(all(lo>0 for lo,hi in det_boxes),'Three positive cyclic minors persist throughout declared agreement-scale boxes')
    certificate=p.save('exact_three_failed_sides_two_current_columns_obstruction_v1.json',dict(
        status='EXACT_INFEASIBILITY_OF_STORED_TWO_COLUMN_CURRENT_AFFINE_MODEL',input_bindings=bindings,
        existing_direction_indices=[6,21],rows=rows,exact_nonnegative_multipliers=[str(x) for x in weights],
        multiplier_floats=[float(x) for x in weights],exact_column_residuals=[str(x) for x in residuals],
        exact_weighted_base_slack=str(rhs),weighted_base_slack_float=float(rhs),
        proof='Any scalar pair satisfying all three affine slack inequalities would have a nonnegative weighted sum. The exact weighted derivative is zero in both columns, while the weighted base slack is negative. Therefore no scalar pair satisfies these three affine guards simultaneously.',
        agreement_scale_cyclic_minor_intervals=[[str(lo),str(hi)] for lo,hi in det_boxes],
        agreement_scale_boxes_are_not_certified_network_derivative_error_bounds=True,
        exact_for_stored_Float64_coefficients_only=True,global_nonlinear_infeasibility_claim=False,
        no_parameter_coefficients_or_loss_weights_selected=True,new_solver_calls=0,new_GPU_calls=0,optimizer_updates=0))
    physical=p.read(plan['physical_plan_binding']['path']);old=arrays(physical['inputs']['arrays']['binding']['path'])
    response=old['primitive_response'][1];projections=[]
    for j in range(23):
        value=F(0)
        for k,side in enumerate(SIDE_INDICES):
            sign=-1 if side%2==0 else 1
            value+=weights[k]*sign*F(response[(side//2)*23+j])
        projections.append(dict(existing_direction_index=j,old_E346_weighted_slack_slope_exact=str(value),
                                 old_E346_weighted_slack_slope_float=float(value),current_slope_measured=j in (6,21)))
    remaining=[r for r in projections if not r['current_slope_measured']]
    selected=max(remaining,key=lambda r:abs(F(r['old_E346_weighted_slack_slope_exact'])))
    index=selected['existing_direction_index'];catalog=p.read(plan['direction_catalog_binding']['path'])
    selection=p.save('remaining_existing_columns_old_projection_selection_v1.json',dict(
        status='OLD_ANCHOR_SELECTION_DIAGNOSTIC_NOT_CURRENT_RESPONSE',certificate_binding=certificate,
        all23_old_projections=projections,selection_rule='Largest absolute old projected slack response among the21 unmeasured existing columns; no new gradient or parameter direction.',
        selected_existing_index=index,selected_old_projection=selected,
        current_response_unknown=True,old_unmeasured_columns_not_mixed_into_current_matrix=True))
    scope=p.save('next_CPU_selected_existing_direction_scope_v1.json',dict(
        status='PREPARED_CPU_THIRD_EXISTING_DIRECTION_CURRENT_POINT_MEASUREMENT',
        scope='Prepare one complementary current-point JVP along the selected already-existing direction, at the same immutable E470 point. Use the exact three-side two-column local obstruction and old projection only to choose which unknown current column to measure. Do not claim the old projection equals the current response, or global nonlinear infeasibility. Preserve raw normalization sign, positive existing orientation, all original current/primal bytes and GPU/CPU lifecycle checks. First CPU source/real saved-data replay; freeze a later separately accounted single JVP. No parameter/output point, step, solver, new gradient direction, training/default/holdout change. Existing user time authorization persists.',
        certificate_binding=certificate,selection_binding=selection,
        current_two_column_registry_binding=p.c.snapshot(p.NS+'/admitted_same_E470_current_columns06_21_v1.json')['binding'],
        selected_existing_direction=catalog['directions'][index],existing_orientation=1,
        original_normalized_direction_named_digest=plan['normalized_direction_named_digests'][index],
        input_bindings=[p.c.snapshot(ns+'/independent_actual_current_point_response_readback_v1.json')['binding'] for ns in namespaces],
        new_GPU_calls=0,new_model_calls=0,new_parameter_points=0,new_solver_calls=0))
    print(json.dumps(dict(status='EXACT_TWO_COLUMN_LOCAL_OBSTRUCTION_CONFIRMED',weights=[float(x) for x in weights],
                         residuals=[str(x) for x in residuals],weighted_slack=float(rhs),
                         next_existing_direction=index,old_projected_slack=selected['old_E346_weighted_slack_slope_float'],
                         scope_binding=scope)))


if __name__=='__main__':main()
